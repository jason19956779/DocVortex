"""Hybrid-mode paragraph candidate extraction, geometric evaluation, and continuation resolution."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any, Literal

from ...foundation._text import is_hyphen_at_line_end
from ...geometry import normalize_bbox
from ...schema import BlockType
from ..paragraphs import (
    LINE_STOP_FLAG,
    SENTENCE_END_FLAGS,
    SINGLE_LINE_MIN_ALIGNED_LOOKAHEAD,
    _aligned_following_lines,
    _bbox_for_calculation,
    _bbox_union,
    _collect_following_same_orientation_lines,
    _is_forward_column_wrap,
    _is_indented_body_paragraph,
    _is_vertical_text_block_by_lines,
    _line_height,
    _line_width,
    _metric_line_bboxes,
    _normalized_text_content,
    _virtual_single_line_bbox,
)
from .views import SKIP, VISUALS

Block = dict[str, Any]
Pages = list[Block]
CalculationBBox = tuple[int, int, int, int]
OrderedBlock = tuple[int, int, Block]

ContinuationDecision = Literal["continue", "separate", "uncertain"]
ResolverMode = Literal["hybrid", "resolver_only", "disabled"]
BoundaryKind = Literal["same_page_column", "next_page", "cross_figure_page"]
ContinuationResolver = Callable[["ParagraphCandidate"], ContinuationDecision | dict[str, Any]]

_VALID_DECISIONS: set[str] = {"continue", "separate", "uncertain"}
_MIN_RESCUE_BLOCK_WIDTH_RATIO: float = 0.14
_RAGGED_RIGHT_MIN_FILL: float = 0.85
_SINGLE_LINE_MAX_P_BOUNDARY: float = 0.10
_BASELINE_VETO_MIN_P_BOUNDARY: float = 0.85
_LIST_OR_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bullet symbols at line start
    re.compile(r"^[-*+•●○▪▫◦‣⁃–—](?:\s|$)"),
    # Bracketed numeric citations / list items like [1] Smith
    re.compile(r"^[\[［]\d{1,3}[\]］](?:\s|$)"),
    # Parenthesized short markers like (1) First, (a) Item, (iv) Note (exclude years like (2019))
    re.compile(r"^[（(](?:\d{1,2}|[A-Za-z]|[ivxlcdmIVXLCDM]{1,4})[)）](?:\s|$)"),
    # Numbered headings/items like 1. Introduction, 2.3 Methods (section numbers start >= 1, excluding decimals like 0.05)
    re.compile(r"^[1-9]\d?(?:\.\d{1,2})+(?:\s+|$)"),
    re.compile(r"^\d{1,2}[.．、](?:\s+|$)"),
    # Short numbered list items with closing parenthesis like 2) Second (exclude years like 2019))
    re.compile(r"^\d{1,2}[)）](?:\s+|$)"),
    # Single-letter list items like A. Item, b) Subitem
    re.compile(r"^[A-Za-z][.．、)）]\s+"),
    # CJK numeric list items and circled numerals
    re.compile(r"^(?:[一二三四五六七八九十百]+[、.．)）]|[①-⑳])"),
)


@dataclass(frozen=True, slots=True)
class ParagraphCandidate:
    """Immutable boundary candidate with preserved pre-strip text and layout signals."""

    key: str
    candidate: str
    page_gap: int
    boundary: BoundaryKind
    previous_text: str
    next_text: str
    previous_text_normalized: str
    next_text_normalized: str
    previous_tail: str
    next_head: str
    geometry_ok: bool
    previous_line_fill_ratio: float
    previous_last_line_full: bool
    next_line_indent_ratio: float
    next_line_indented: bool
    page_has_indented_body_paragraph: bool
    column_width_ratio: float
    previous_line_count: int
    next_line_count: int
    next_starts_bold: bool
    next_starts_list_item: bool
    previous_ends_colon: bool
    previous_ends_sentence: bool
    previous_ends_stop: bool
    baseline_joined: bool
    baseline_reason: str
    previous_block_width_ratio: float = 1.0
    same_page_order_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate fields into JSON-safe primitives."""
        return asdict(self)


def _starts_list_or_heading_item(text: str) -> bool:
    """Detect list items or numbered headings while preserving years (2019)) and decimals (1.5×)."""
    stripped = text.lstrip()
    if not stripped:
        return False
    return any(pattern.match(stripped) is not None for pattern in _LIST_OR_HEADING_PATTERNS)


def _normalize_inline_spans_with_math(spans: Iterable[dict[str, Any]]) -> str:
    """Extract plain text while replacing inline equations with a stable <MATH> placeholder."""
    parts: list[str] = []
    for span in spans:
        span_type = span.get("type")
        if span_type == "equation_inline":
            parts.append("<MATH>")
        elif span_type in {"text", "code_inline"}:
            content = span.get("content")
            if isinstance(content, str):
                parts.append(content)
        elif span_type == "hyperlink":
            children = span.get("content")
            if isinstance(children, list):
                parts.append(_normalize_inline_spans_with_math(c for c in children if isinstance(c, dict)))
    return "".join(parts).strip()


def _normalized_text_with_math(block: Block) -> str:
    """Return math-normalized text for a raw text/ref_text block."""
    content = block.get("content")
    if not isinstance(content, list):
        return ""
    return _normalize_inline_spans_with_math(item for item in content if isinstance(item, dict))


def _starts_bold(block: Block) -> bool:
    """Return True if the first visible inline span carries bold styling."""
    content = block.get("content")
    if not isinstance(content, list):
        return False
    for span in content:
        if not isinstance(span, dict):
            continue
        text = span.get("content")
        if isinstance(text, str) and not text.strip():
            continue
        styles = span.get("styles")
        return bool(isinstance(styles, list) and "bold" in styles)
    return False


def _resolve_block_by_address(
    pages_by_idx: dict[int, list[Block]],
    address: str,
) -> tuple[int, Block, Block] | None:
    """Resolve 'page/idx' or list-tail 'page/idx/child_idx' into (page_idx, root_block, target_block)."""
    parts = address.split("/")
    if len(parts) == 2:
        page_idx, block_idx = int(parts[0]), int(parts[1])
        root = next((b for b in pages_by_idx.get(page_idx, []) if b.get("index") == block_idx), None)
        return (page_idx, root, root) if root is not None else None
    if len(parts) == 3:
        page_idx, block_idx, child_idx = int(parts[0]), int(parts[1]), int(parts[2])
        root = next((b for b in pages_by_idx.get(page_idx, []) if b.get("index") == block_idx), None)
        if root is None or root.get("type") != BlockType.LIST:
            return None
        content = root.get("content")
        if not isinstance(content, list) or not (0 <= child_idx < len(content)):
            return None
        child = content[child_idx]
        return (page_idx, root, child) if isinstance(child, dict) else None
    return None


def _build_ordered_blocks(pages: Pages) -> tuple[list[OrderedBlock], dict[tuple[int, int], int]]:
    """Build ordered (page_idx, order_idx, block) sequence and (page_idx, block_index) -> pos lookup."""
    ordered: list[OrderedBlock] = []
    pos_by_id: dict[tuple[int, int], int] = {}
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for order_idx, block in enumerate(blocks):
            if isinstance(block, dict):
                idx = len(ordered)
                ordered.append((page_idx, order_idx, block))
                block_index = block.get("index")
                if type(block_index) is int:
                    pos_by_id[(page_idx, block_index)] = idx
    return ordered, pos_by_id


def _tail_fill_metrics(
    lines: list[Any],
    *,
    is_vertical: bool,
) -> tuple[float, bool]:
    """Compute trailing line fill ratio and flush-end check across >=1 metric lines."""
    if not lines:
        return 0.0, False
    if len(lines) == 1:
        return 1.0, True
    union = _bbox_union(lines)
    last_line = lines[-1]
    if is_vertical:
        last_thick = _line_width(last_line)
        span = max(union[3] - union[1], 1)
        fill_ratio = (_line_height(last_line) / span) if last_thick > 0 else 0.0
        last_full = (last_thick > 0) and (abs(union[3] - last_line[3]) < last_thick) and (fill_ratio >= 0.50)
        return round(fill_ratio, 4), bool(last_full)
    last_thick = _line_height(last_line)
    span = max(union[2] - union[0], 1)
    fill_ratio = (_line_width(last_line) / span) if last_thick > 0 else 0.0
    last_full = (last_thick > 0) and (abs(union[2] - last_line[2]) < last_thick) and (fill_ratio >= 0.50)
    return round(fill_ratio, 4), bool(last_full)


def _block_reading_width_ratio(block: Block, *, is_vertical: bool) -> float:
    """Return normalized [0, 1] reading-line width of `block` from its raw bbox."""
    raw_bbox = block.get("bbox")
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return 1.0
    vals = [float(v) for v in raw_bbox]
    scale = 1000.0 if max(abs(v) for v in vals) > 1.5 else 1.0
    span = (vals[3] - vals[1]) if is_vertical else (vals[2] - vals[0])
    return round(max(0.0, min(1.0, span / scale)), 4)


def _evaluate_geometry(
    current_block: Block,
    previous_block: Block,
    *,
    ordered_blocks: list[OrderedBlock],
    current_ordered_index: int,
    current_page_idx: int,
    page_gap: int,
) -> tuple[bool, float, bool, float, bool, float, int, int, bool]:
    """Evaluate Hybrid-mode geometric continuation without cross-page y-overlap bugs."""
    cur_lines = _metric_line_bboxes(current_block)
    prev_lines = _metric_line_bboxes(previous_block)
    cur_bbox = _bbox_for_calculation(current_block.get("bbox"))
    prev_bbox = _bbox_for_calculation(previous_block.get("bbox"))
    if not cur_lines or not prev_lines or cur_bbox is None or prev_bbox is None:
        return False, 0.0, False, 0.0, False, 0.0, len(prev_lines), len(cur_lines), False

    cur_vertical = _is_vertical_text_block_by_lines(cur_lines)
    prev_vertical = _is_vertical_text_block_by_lines(prev_lines)
    if cur_vertical != prev_vertical:
        return False, 0.0, False, 0.0, False, 0.0, len(prev_lines), len(cur_lines), False

    # Cross-page continuations may sit below a top figure/table on the next page (current_bbox[1] >= previous_bbox[3]).
    same_page_order_ok = (
        (True if page_gap > 0 else (cur_bbox[2] > prev_bbox[0]))
        if cur_vertical
        else (
            True
            if page_gap > 0
            else (cur_bbox[1] < prev_bbox[3] and _is_forward_column_wrap(current_block, previous_block))
        )
    )

    # Single-line current blocks use following aligned lines on the same page to establish column span & flush-left.
    effective_cur_lines = cur_lines
    lookahead_left_median: float | None = None
    if len(cur_lines) == 1:
        if len(prev_lines) <= 1:
            fill_ratio, last_full = _tail_fill_metrics(prev_lines, is_vertical=cur_vertical)
            return (
                False,
                fill_ratio,
                last_full,
                0.0,
                False,
                0.0,
                len(prev_lines),
                len(cur_lines),
                same_page_order_ok,
            )
        following = _collect_following_same_orientation_lines(
            ordered_blocks,
            current_ordered_index,
            current_page_idx=current_page_idx,
            current_type=BlockType.TEXT,
            is_vertical=cur_vertical,
        )
        aligned = _aligned_following_lines(cur_lines[0], following, is_vertical=cur_vertical)
        if len(aligned) < SINGLE_LINE_MIN_ALIGNED_LOOKAHEAD:
            fill_ratio, last_full = _tail_fill_metrics(prev_lines, is_vertical=cur_vertical)
            return (
                False,
                fill_ratio,
                last_full,
                0.0,
                False,
                0.0,
                len(prev_lines),
                len(cur_lines),
                same_page_order_ok,
            )
        effective_cur_lines = [_virtual_single_line_bbox(cur_lines[0], aligned, is_vertical=cur_vertical)]
        lookahead_left_median = float(median(line[1] if cur_vertical else line[0] for line in aligned))

    cur_union = _bbox_union(effective_cur_lines)
    prev_union = _bbox_union(prev_lines)
    first_line = effective_cur_lines[0]
    last_line = prev_lines[-1]

    if cur_vertical:
        first_thick = _line_width(first_line)
        last_thick = _line_width(last_line)
        if first_thick <= 0 or last_thick <= 0:
            return False, 0.0, False, 0.0, False, 0.0, len(prev_lines), len(cur_lines), same_page_order_ok
        prev_span = max(prev_union[3] - prev_union[1], 1)
        cur_span = max(cur_union[3] - cur_union[1], 1)
        fill_ratio = _line_height(last_line) / prev_span
        last_full = abs(prev_union[3] - last_line[3]) < last_thick and fill_ratio >= 0.50
        ref_start = lookahead_left_median if lookahead_left_median is not None else float(cur_union[1])
        indent_delta = first_line[1] - ref_start
        indented = abs(indent_delta) >= first_thick / 2
        indent_ratio = indent_delta / first_thick
        width_ratio = min(cur_span, prev_span) / max(cur_span, prev_span)
        width_ok = abs(cur_span - prev_span) < min(cur_span, prev_span)
        geom_ok = bool(last_full and not indented and width_ok and same_page_order_ok)
        return (
            geom_ok,
            round(fill_ratio, 4),
            last_full,
            round(indent_ratio, 4),
            indented,
            round(width_ratio, 4),
            len(prev_lines),
            len(cur_lines),
            same_page_order_ok,
        )

    first_thick = _line_height(first_line)
    last_thick = _line_height(last_line)
    if first_thick <= 0 or last_thick <= 0:
        return False, 0.0, False, 0.0, False, 0.0, len(prev_lines), len(cur_lines), same_page_order_ok
    prev_span = max(prev_union[2] - prev_union[0], 1)
    cur_span = max(cur_union[2] - cur_union[0], 1)
    fill_ratio = _line_width(last_line) / prev_span
    last_full = abs(prev_union[2] - last_line[2]) < last_thick and fill_ratio >= 0.50
    ref_start = lookahead_left_median if lookahead_left_median is not None else float(cur_union[0])
    indent_delta = first_line[0] - ref_start
    indented = abs(indent_delta) >= first_thick / 2
    indent_ratio = indent_delta / first_thick
    width_ratio = min(cur_span, prev_span) / max(cur_span, prev_span)
    width_ok = abs(cur_span - prev_span) < min(cur_span, prev_span)
    geom_ok = bool(last_full and not indented and width_ok and same_page_order_ok)
    return (
        geom_ok,
        round(fill_ratio, 4),
        last_full,
        round(indent_ratio, 4),
        indented,
        round(width_ratio, 4),
        len(prev_lines),
        len(cur_lines),
        same_page_order_ok,
    )


def _same_page_isolated_bridge(
    pages_by_idx: dict[int, list[Block]],
    cur_key: str,
    cand_key: str,
) -> tuple[int, int] | None:
    """Return (page_idx, block_index) when cur_key can bridge same-page _stage1b_isolated block(s) to cand_key."""
    if cur_key.count("/") != 1 or cand_key.count("/") != 1:
        return None
    try:
        cur_page_s, cur_idx_s = cur_key.split("/")
        prev_page_s, prev_idx_s = cand_key.split("/")
        cur_page, cur_idx = int(cur_page_s), int(cur_idx_s)
        prev_page, prev_idx = int(prev_page_s), int(prev_idx_s)
    except ValueError:
        return None
    if prev_page != cur_page:
        return None
    page_blocks = pages_by_idx.get(cur_page)
    if not isinstance(page_blocks, list):
        return None

    prev_pos: int | None = None
    cur_pos: int | None = None
    for pos, blk in enumerate(page_blocks):
        if not isinstance(blk, dict):
            continue
        bidx = blk.get("index")
        if bidx == prev_idx:
            prev_pos = pos
        elif bidx == cur_idx:
            cur_pos = pos
    if prev_pos is None or cur_pos is None or prev_pos >= cur_pos:
        return None

    prev_block = page_blocks[prev_pos]
    cur_block = page_blocks[cur_pos]
    if prev_block.get("type") != BlockType.TEXT or cur_block.get("type") != BlockType.TEXT:
        return None
    if (
        cur_block.get("anchor")
        or cur_block.get("continues_from") is not None
        or cur_block.get("_caption_fragment")
        or cur_block.get("_stage1b_isolated")
        or prev_block.get("_stage1b_isolated")
        or prev_block.get("_caption_fragment")
    ):
        return None

    saw_isolated = False
    for between in page_blocks[prev_pos + 1 : cur_pos]:
        if not isinstance(between, dict):
            return None
        btype = between.get("type")
        if btype == BlockType.TEXT:
            if not between.get("_stage1b_isolated"):
                return None
            saw_isolated = True
        elif btype not in SKIP:
            return None
    return (prev_page, prev_idx) if saw_isolated else None


def extract_paragraph_candidates(
    pages: Pages,
    figure_pages: set[int],
    full: dict[str, Block],
    filtered: dict[str, Block],
) -> list[ParagraphCandidate]:
    """Extract structurally reachable wrap/cross-page text pairs before lines metadata is stripped."""
    pages_by_idx: dict[int, list[Block]] = {
        page["page_idx"]: page["blocks"]
        for page in pages
        if isinstance(page, dict) and type(page.get("page_idx")) is int and isinstance(page.get("blocks"), list)
    }
    page_has_indent: dict[int, bool] = {
        page_idx: any(_is_indented_body_paragraph(block) for block in blocks if isinstance(block, dict))
        for page_idx, blocks in pages_by_idx.items()
    }
    ordered_blocks, pos_by_id = _build_ordered_blocks(pages)

    candidates: list[ParagraphCandidate] = []
    for key, row in filtered.items():
        if key not in full:
            continue
        reason = row.get("reason")
        if reason not in {"accepted", "predicate_rejected"}:
            continue
        cand_addr = row.get("candidate")
        if not cand_addr:
            continue
        if full[key].get("candidate") != cand_addr and _same_page_isolated_bridge(pages_by_idx, key, cand_addr) is None:
            continue

        resolved_cur = _resolve_block_by_address(pages_by_idx, key)
        resolved_prev = _resolve_block_by_address(pages_by_idx, cand_addr)
        if resolved_cur is None or resolved_prev is None:
            continue
        cur_page, cur_root, cur_block = resolved_cur
        prev_page, prev_root, prev_block = resolved_prev
        if cur_root is not cur_block or cur_block.get("type") != BlockType.TEXT:
            continue
        if (
            cur_block.get("_caption_fragment")
            or cur_block.get("_stage1b_isolated")
            or cur_block.get("_paragraph_boundary")
            or cur_block.get("_reference_start") is not None
            or cur_block.get("anchor")
            or cur_block.get("continues_from") is not None
            or "_pdf_structure" in cur_block
            or "_pdf_structure" in prev_block
        ):
            continue

        page_gap = cur_page - prev_page
        if page_gap < 0:
            continue
        if page_gap == 0:
            if not _is_forward_column_wrap(cur_block, prev_block):
                continue
            boundary: BoundaryKind = "same_page_column"
        elif page_gap == 1:
            boundary = "next_page"
        else:
            gap_pages = range(prev_page + 1, cur_page)
            if prev_root is not prev_block or prev_block.get("type") != BlockType.TEXT:
                continue
            if not figure_pages or not all(idx in figure_pages for idx in gap_pages):
                continue
            boundary = "cross_figure_page"

        ordered_idx = pos_by_id.get((cur_page, cur_block["index"]))
        if ordered_idx is None:
            continue

        (
            geom_ok,
            fill_ratio,
            last_full,
            indent_ratio,
            indented,
            width_ratio,
            prev_line_count,
            cur_line_count,
            same_page_order_ok,
        ) = _evaluate_geometry(
            cur_block,
            prev_block,
            ordered_blocks=ordered_blocks,
            current_ordered_index=ordered_idx,
            current_page_idx=cur_page,
            page_gap=page_gap,
        )
        prev_vertical = _is_vertical_text_block_by_lines(_metric_line_bboxes(prev_block))
        prev_block_width_ratio = _block_reading_width_ratio(prev_block, is_vertical=prev_vertical)

        prev_text = _normalized_text_content(prev_block)
        cur_text = _normalized_text_content(cur_block)
        prev_norm = _normalized_text_with_math(prev_block)
        cur_norm = _normalized_text_with_math(cur_block)
        if not prev_text or not cur_text:
            continue

        candidates.append(
            ParagraphCandidate(
                key=key,
                candidate=cand_addr,
                page_gap=page_gap,
                boundary=boundary,
                previous_text=prev_text,
                next_text=cur_text,
                previous_text_normalized=prev_norm,
                next_text_normalized=cur_norm,
                previous_tail=prev_norm[-300:],
                next_head=cur_norm[:300],
                geometry_ok=geom_ok,
                previous_line_fill_ratio=fill_ratio,
                previous_last_line_full=last_full,
                next_line_indent_ratio=indent_ratio,
                next_line_indented=indented,
                page_has_indented_body_paragraph=page_has_indent.get(cur_page, False),
                column_width_ratio=width_ratio,
                previous_line_count=prev_line_count,
                next_line_count=cur_line_count,
                next_starts_bold=_starts_bold(cur_block),
                next_starts_list_item=_starts_list_or_heading_item(cur_text),
                previous_ends_colon=prev_text.endswith((":", "：")),
                previous_ends_sentence=prev_text.endswith(SENTENCE_END_FLAGS),
                previous_ends_stop=prev_text.endswith(LINE_STOP_FLAG),
                baseline_joined=row.get("join") is not None,
                baseline_reason=str(reason),
                previous_block_width_ratio=prev_block_width_ratio,
                same_page_order_ok=same_page_order_ok,
            )
        )
    return candidates


def _renderer_predecessor(pages: Pages, target_key: str) -> str | None:
    """Mirror planner._merge_continued_text_blocks predecessor tracking for continues_prev safety."""
    previous_text: str | None = None
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_idx = block.get("index")
            if type(block_idx) is not int:
                continue
            key = f"{page_idx}/{block_idx}"
            block_type = block.get("type")
            if block_type == BlockType.TEXT:
                if block.get("continues_from") is not None:
                    if key == target_key:
                        return None
                    previous_text = None
                    continue
                if key == target_key:
                    return previous_text
                anchored = isinstance(block.get("anchor"), str) and bool(block["anchor"].strip())
                if not (block.get("continues_prev") is True and not anchored and previous_text is not None):
                    previous_text = key
            elif block_type == BlockType.LIST:
                content = block.get("content")
                if (
                    block.get("sub_type") == BlockType.TEXT
                    and isinstance(content, list)
                    and content
                    and isinstance(content[-1], dict)
                    and content[-1].get("type") == BlockType.TEXT
                ):
                    previous_text = f"{key}/{len(content) - 1}"
                else:
                    previous_text = None
    return None


def _normalize_resolver_output(raw: ContinuationDecision | dict[str, Any]) -> tuple[ContinuationDecision, dict[str, Any]]:
    """Validate and normalize a resolver return value into (decision, metadata)."""
    if isinstance(raw, str):
        if raw not in _VALID_DECISIONS:
            raise ValueError(f"Invalid continuation decision: {raw!r}")
        return raw, {"decision": raw}
    if isinstance(raw, dict):
        decision = raw.get("decision")
        if decision not in _VALID_DECISIONS:
            raise ValueError(f"Invalid continuation decision in dict: {decision!r}")
        return decision, dict(raw)
    raise TypeError(f"Unsupported continuation resolver output type: {type(raw).__name__}")


def _hybrid_indentation_allows(candidate: ParagraphCandidate) -> bool:
    """Deterministic Hybrid indentation rule for unjoined, geometrically valid wraps."""
    return bool(
        candidate.page_has_indented_body_paragraph
        and candidate.previous_last_line_full
        and not candidate.next_line_indented
        and not candidate.next_starts_list_item
        and not candidate.previous_ends_colon
        and not (candidate.next_starts_bold and candidate.previous_ends_stop)
    )


def _is_filtered_veto(block: Block, full_row: Block, filtered_row: Block) -> bool:
    """Veto only when a caption fragment or structurally different filtered candidate disagrees."""
    return bool(
        block.get("_caption_fragment")
        or full_row.get("candidate") != filtered_row.get("candidate")
        or filtered_row.get("reason") not in {"accepted", "predicate_rejected"}
    )


def _neural_relaxed_geometry_allows(candidate: ParagraphCandidate) -> tuple[bool, bool]:
    """Allow bounded neural adjudication on ragged-right or single-line tail wraps."""
    if not (
        candidate.same_page_order_ok
        and not candidate.next_line_indented
        and not candidate.next_starts_bold
        and not candidate.next_starts_list_item
        and not candidate.previous_ends_colon
        and not candidate.previous_ends_sentence
        and candidate.previous_block_width_ratio >= _MIN_RESCUE_BLOCK_WIDTH_RATIO
    ):
        return False, False

    if candidate.previous_line_fill_ratio >= _RAGGED_RIGHT_MIN_FILL and candidate.column_width_ratio >= 0.50:
        return True, False

    next_first = candidate.next_text.lstrip()[:1]
    if (
        candidate.next_line_count == 1
        and (candidate.previous_line_count == 1 or candidate.previous_line_fill_ratio >= _RAGGED_RIGHT_MIN_FILL)
        and bool(next_first)
        and next_first.islower()
    ):
        return True, True
    return False, False


def _decision_record(
    candidate: ParagraphCandidate,
    *,
    decision: ContinuationDecision,
    source: str,
    applied: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a structured adjudication log entry with optional resolver metrics."""
    record: dict[str, Any] = {
        "key": candidate.key,
        "candidate": candidate.candidate,
        "decision": decision,
        "source": source,
        "applied": applied,
    }
    if extra:
        for field_name in ("score", "p_boundary", "p_continue", "model"):
            if field_name in extra:
                record[field_name] = extra[field_name]
    return record


def resolve_paragraph_continuations(
    pages: Pages,
    candidates: list[ParagraphCandidate],
    *,
    full: dict[str, Block],
    filtered: dict[str, Block],
    resolver: ContinuationResolver | None = None,
    mode: ResolverMode = "hybrid",
) -> dict[str, Any]:
    """Apply Hybrid indentation rescue and/or an external continuation resolver on unjoined candidates."""
    if mode not in {"hybrid", "resolver_only", "disabled"}:
        raise ValueError(f"Unsupported resolver mode: {mode!r}")

    pages_by_idx: dict[int, list[Block]] = {
        page["page_idx"]: page["blocks"]
        for page in pages
        if isinstance(page, dict) and type(page.get("page_idx")) is int and isinstance(page.get("blocks"), list)
    }

    rescued: list[str] = []
    decisions: list[dict[str, Any]] = []

    for candidate in candidates:
        resolved = _resolve_block_by_address(pages_by_idx, candidate.key)
        if resolved is None:
            continue
        _, _, block = resolved
        currently_joined = bool(block.get("continues_prev") or block.get("continues_from"))
        if currently_joined:
            if mode != "disabled" and not candidate.previous_ends_sentence:
                if candidate.previous_line_count > 1 and 0.0 < candidate.previous_line_fill_ratio < 0.50:
                    block.pop("continues_prev", None)
                    block.pop("continues_from", None)
                    decisions.append(
                        _decision_record(
                            candidate,
                            decision="separate",
                            source="baseline_low_fill_veto",
                            applied=False,
                        )
                    )
                    continue
                if resolver is not None:
                    veto_dec, veto_extra = _normalize_resolver_output(resolver(candidate))
                    if veto_dec == "separate" and float(veto_extra.get("p_boundary", 0.0)) >= _BASELINE_VETO_MIN_P_BOUNDARY:
                        block.pop("continues_prev", None)
                        block.pop("continues_from", None)
                        decisions.append(
                            _decision_record(
                                candidate,
                                decision="separate",
                                source="resolver_baseline_veto",
                                applied=False,
                                extra=veto_extra,
                            )
                        )
                        continue
            decisions.append(
                _decision_record(
                    candidate,
                    decision="continue",
                    source="baseline",
                    applied=True,
                )
            )
            continue

        filtered_row = filtered.get(candidate.key, {})
        bridge_target = (
            _same_page_isolated_bridge(pages_by_idx, candidate.key, candidate.candidate)
            if (not block.get("_caption_fragment") and not block.get("_stage1b_isolated"))
            else None
        )
        can_bridge = bridge_target is not None and filtered_row.get("reason") in {"accepted", "predicate_rejected"}
        if not can_bridge and _is_filtered_veto(block, full.get(candidate.key, {}), filtered_row):
            decisions.append(
                _decision_record(
                    candidate,
                    decision="separate",
                    source="filtered_veto",
                    applied=False,
                )
            )
            continue

        if mode == "disabled":
            decisions.append(
                _decision_record(
                    candidate,
                    decision="separate",
                    source="disabled",
                    applied=False,
                )
            )
            continue

        if candidate.previous_block_width_ratio < _MIN_RESCUE_BLOCK_WIDTH_RATIO:
            decisions.append(
                _decision_record(
                    candidate,
                    decision="separate",
                    source="narrow_column_rejected",
                    applied=False,
                )
            )
            continue

        decision: ContinuationDecision = "separate"
        source = "unchanged"
        extra: dict[str, Any] = {}

        if candidate.geometry_ok:
            use_deterministic = (
                mode == "hybrid"
                and (resolver is None or candidate.previous_ends_sentence or not candidate.previous_ends_stop)
                and _hybrid_indentation_allows(candidate)
            )
            if use_deterministic:
                decision = "continue"
                source = "hybrid_indentation"
            elif resolver is not None:
                decision, extra = _normalize_resolver_output(resolver(candidate))
                source = str(extra.get("model") or "resolver")
        else:
            if resolver is None:
                decisions.append(
                    _decision_record(
                        candidate,
                        decision="separate",
                        source="geometry_rejected",
                        applied=False,
                    )
                )
                continue
            allowed, is_single_line_tail = _neural_relaxed_geometry_allows(candidate)
            if not allowed:
                decisions.append(
                    _decision_record(
                        candidate,
                        decision="separate",
                        source="geometry_rejected",
                        applied=False,
                    )
                )
                continue
            decision, extra = _normalize_resolver_output(resolver(candidate))
            base_model = str(extra.get("model") or "resolver")
            source = f"{base_model}_single_line" if is_single_line_tail else f"{base_model}_relaxed"
            if (
                is_single_line_tail
                and decision == "continue"
                and "p_boundary" in extra
                and float(extra["p_boundary"]) > _SINGLE_LINE_MAX_P_BOUNDARY
            ):
                decision = "separate"
                source = f"{source}:threshold"

        applied = False
        if decision == "continue":
            if _renderer_predecessor(pages, candidate.key) == candidate.candidate:
                block["continues_prev"] = True
                rescued.append(candidate.key)
                applied = True
            elif bridge_target is not None:
                block.pop("continues_prev", None)
                block["continues_from"] = {"page_idx": bridge_target[0], "block_index": bridge_target[1]}
                rescued.append(candidate.key)
                applied = True
            else:
                source = f"{source}:unreachable"

        decisions.append(
            _decision_record(
                candidate,
                decision=decision,
                source=source,
                applied=applied,
                extra=extra,
            )
        )

    return {
        "mode": mode,
        "candidates": [candidate.to_dict() for candidate in candidates],
        "rescued": rescued,
        "decisions": decisions,
    }


def _is_beside_visual(box: tuple[float, float, float, float], visual_boxes: list[tuple[float, float, float, float]]) -> bool:
    """Return True if a text block overlaps vertically with a horizontally disjoint visual within gutter tolerance."""
    for vbox in visual_boxes:
        if min(box[3], vbox[3]) - max(box[1], vbox[1]) > 0.0:
            gap = max(box[0] - vbox[2], vbox[0] - box[2])
            if 0.0 <= gap <= 0.12:
                return True
    return False


def link_side_float_wraparound_paragraphs(pages: Pages) -> list[str]:
    """Bridge same-page prose split across side-floated visuals when outer margin and syntax confirm continuation."""
    linked: list[str] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        if any(isinstance(b, dict) and "_pdf_structure" in b for b in blocks):
            continue
        visual_boxes = [
            vbox
            for b in blocks
            if isinstance(b, dict) and b.get("type") in VISUALS and (vbox := normalize_bbox(b.get("bbox"))) is not None
        ]
        if not visual_boxes:
            continue

        for cur_pos, cur_block in enumerate(blocks):
            if not isinstance(cur_block, dict) or cur_block.get("type") != BlockType.TEXT:
                continue
            cur_idx = cur_block.get("index")
            if (
                type(cur_idx) is not int
                or cur_block.get("continues_prev")
                or cur_block.get("continues_from") is not None
                or cur_block.get("anchor")
                or cur_block.get("_stage1b_isolated")
                or cur_block.get("_caption_fragment")
                or cur_block.get("_paragraph_boundary")
                or cur_block.get("_reference_start") is not None
                or _starts_bold(cur_block)
            ):
                continue
            cur_box = normalize_bbox(cur_block.get("bbox"))
            if cur_box is None:
                continue
            cur_text = _normalized_text_content(cur_block)
            if not cur_text or _starts_list_or_heading_item(cur_text):
                continue

            prev_pos: int | None = None
            intervening: list[Block] = []
            valid_gap = True
            for scan in range(cur_pos - 1, -1, -1):
                candidate = blocks[scan]
                if not isinstance(candidate, dict):
                    valid_gap = False
                    break
                ctype = candidate.get("type")
                if ctype == BlockType.TEXT and not candidate.get("_stage1b_isolated"):
                    prev_pos = scan
                    break
                if ctype in SKIP or (ctype == BlockType.TEXT and candidate.get("_stage1b_isolated")):
                    intervening.append(candidate)
                else:
                    valid_gap = False
                    break
            if not valid_gap or prev_pos is None:
                continue

            prev_block = blocks[prev_pos]
            prev_idx = prev_block.get("index")
            if (
                type(prev_idx) is not int
                or prev_block.get("_caption_fragment")
                or prev_block.get("_stage1b_isolated")
            ):
                continue
            prev_box = normalize_bbox(prev_block.get("bbox"))
            if prev_box is None:
                continue
            prev_text = _normalized_text_content(prev_block)
            if not prev_text or prev_text.endswith(SENTENCE_END_FLAGS) or prev_text.endswith((":", "：")):
                continue

            has_intervening_visual = any(b.get("type") in VISUALS for b in intervening)
            if not (
                has_intervening_visual
                or _is_beside_visual(prev_box, visual_boxes)
                or _is_beside_visual(cur_box, visual_boxes)
            ):
                continue
            if not (-0.025 <= cur_box[1] - prev_box[3] <= 0.06):
                continue
            shared_margin = abs(cur_box[0] - prev_box[0]) <= 0.03 or abs(cur_box[2] - prev_box[2]) <= 0.03
            horiz_overlap = min(cur_box[2], prev_box[2]) - max(cur_box[0], prev_box[0])
            if not shared_margin or horiz_overlap < 0.10:
                continue
            if not (is_hyphen_at_line_end(prev_text) or cur_text[:1].islower()):
                continue

            cur_key = f"{page_idx}/{cur_idx}"
            prev_key = f"{page_idx}/{prev_idx}"
            if not intervening and _renderer_predecessor(pages, cur_key) == prev_key:
                cur_block["continues_prev"] = True
            else:
                cur_block["continues_from"] = {"page_idx": page_idx, "block_index": prev_idx}
            linked.append(cur_key)
    return linked


__all__ = [
    "BoundaryKind",
    "ContinuationDecision",
    "ContinuationResolver",
    "ParagraphCandidate",
    "ResolverMode",
    "_same_page_isolated_bridge",
    "extract_paragraph_candidates",
    "link_side_float_wraparound_paragraphs",
    "resolve_paragraph_continuations",
]
