"""Deterministic multi-level heading hierarchy inference for Hybrid PDF projection."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)(?:[.)]\s+|\s+)(?=\S)")
_IEEE_SUBSUB_RE = re.compile(r"^(\d+)\)\s+(?=\S)")
_ROMAN_HEADING_RE = re.compile(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+(?=\S)")
_ALPHA_HEADING_RE = re.compile(r"^([A-Z])\.\s+(?=\S)")
_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)
_MAX_SECTION_NUMBER = 40
_MIN_PREFIX_MATCH_LEN = 15
_MIN_CAPS_LETTERS = 4
_ALLCAPS_HEIGHT_RATIO = 0.98


@dataclass(frozen=True, slots=True)
class _OutlineItem:
    """Normalized outline bookmark record decoupled from pypdf/Pydantic objects."""

    title: str
    level: int
    page_idx: int


def _normalize_title_key(text: str) -> str:
    """Normalize a heading or bookmark title for deterministic Unicode-aware matching."""
    return " ".join(_NON_ALNUM_RE.sub(" ", unicodedata.normalize("NFKC", text.lower())).split())


def _strip_heading_number_prefix(text: str) -> str:
    """Strip a leading decimal, appendix, Roman, or uppercase letter section prefix."""
    stripped = text.strip()
    for pattern in (_NUM_HEADING_RE, _ROMAN_HEADING_RE, _ALPHA_HEADING_RE):
        match = pattern.match(stripped)
        if match is not None:
            return stripped[match.end() :].strip()
    return stripped


def _infer_numbering_level(text: str, *, has_roman_sections: bool) -> int | None:
    """Infer Markdown heading level (2..6) from explicit section numbering."""
    stripped = text.strip()
    if has_roman_sections:
        ieee_sub = _IEEE_SUBSUB_RE.match(stripped)
        if ieee_sub is not None and 1 <= int(ieee_sub.group(1)) <= _MAX_SECTION_NUMBER:
            return 4
    match = _NUM_HEADING_RE.match(stripped)
    if match is not None:
        token = match.group(1)
        parts = [part for part in token.split(".") if part]
        if parts and parts[0].isdigit():
            first = int(parts[0])
            if first == 0 or first > _MAX_SECTION_NUMBER:
                return None
        return min(6, 1 + len(parts))
    if _ROMAN_HEADING_RE.match(stripped) is not None:
        return 2
    if has_roman_sections and _ALPHA_HEADING_RE.match(stripped) is not None:
        return 3
    return None


def _is_all_caps_heading(text: str) -> bool:
    """Return True when text contains at least four letters and all letters are uppercase."""
    letters = [ch for ch in text if ch.isalpha()]
    return len(letters) >= _MIN_CAPS_LETTERS and all(ch.isupper() for ch in letters)


def _block_plain_text(block: Mapping[str, Any]) -> str:
    """Extract concatenated plain text from a raw or normalized block payload."""
    content = block.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []

    def _walk(items: list[Any]) -> None:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            val = item.get("content")
            if isinstance(val, list):
                _walk(val)
            elif isinstance(val, str):
                parts.append(val)

    _walk(content)
    return "".join(parts).strip()


def _valid_bbox(raw: object) -> tuple[float, float, float, float] | None:
    """Validate a 4-tuple numeric bbox and return (x0, y0, x1, y1) when positive height."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(val) for val in raw)
    except (TypeError, ValueError):
        return None
    if y1 <= y0 or x1 <= x0:
        return None
    return x0, y0, x1, y1


def _block_line_height(block: Mapping[str, Any]) -> float:
    """Estimate a heading block's single-line height from line boxes or fallback bbox."""
    lines = block.get("lines")
    if isinstance(lines, list):
        heights = [
            box[3] - box[1]
            for line in lines
            if isinstance(line, Mapping) and (box := _valid_bbox(line.get("bbox"))) is not None
        ]
        if heights:
            return statistics.median(heights)
    box = _valid_bbox(block.get("bbox"))
    return (box[3] - box[1]) if box is not None else 0.0


def _coerce_outline_items(pdf_outline: Sequence[Any] | None) -> list[_OutlineItem]:
    """Normalize dict or object outline entries into clean _OutlineItem records."""
    if not pdf_outline:
        return []
    items: list[_OutlineItem] = []
    for entry in pdf_outline:
        if isinstance(entry, Mapping):
            raw_title = entry.get("title")
            raw_level = entry.get("level")
            raw_page_idx = entry.get("page_idx")
        else:
            raw_title = getattr(entry, "title", None)
            raw_level = getattr(entry, "level", None)
            raw_page_idx = getattr(entry, "page_idx", None)
        title = " ".join(str(raw_title or "").split())
        if (
            not title
            or type(raw_level) is not int
            or raw_level < 0
            or type(raw_page_idx) is not int
            or raw_page_idx < 0
        ):
            continue
        items.append(_OutlineItem(title=title, level=raw_level, page_idx=raw_page_idx))
    return items


def _strip_concatenated_child_suffixes(items: list[_OutlineItem]) -> list[_OutlineItem]:
    """Strip a child bookmark title erroneously concatenated onto its same-page parent."""
    if len(items) < 2:
        return list(items)
    cleaned = list(items)
    for idx in range(len(cleaned) - 1):
        curr = cleaned[idx]
        nxt = cleaned[idx + 1]
        if (
            curr.page_idx == nxt.page_idx
            and nxt.level > curr.level
            and nxt.title
            and curr.title.endswith(nxt.title)
        ):
            prefix = curr.title[: -len(nxt.title)].strip()
            if prefix:
                cleaned[idx] = _OutlineItem(title=prefix, level=curr.level, page_idx=curr.page_idx)
    return cleaned


def compute_outline_base_level(
    pdf_outline: Sequence[Any] | None,
    doc_title_keys: Iterable[str] | None = None,
) -> int:
    """Compute the root outline level corresponding to top-level Markdown sections (H2)."""
    items = _coerce_outline_items(pdf_outline)
    if not items:
        return 0
    min_lvl = min(item.level for item in items)
    roots = [item for item in items if item.level == min_lvl]
    has_children = any(item.level > min_lvl for item in items)
    if not has_children:
        return min_lvl
    if len(roots) == 1:
        return min_lvl + 1
    first_root_key = _normalize_title_key(roots[0].title)
    normalized_titles = {key for key in (doc_title_keys or ()) if key}
    if first_root_key and any(
        first_root_key == dk
        or (
            len(dk) >= _MIN_PREFIX_MATCH_LEN
            and len(first_root_key) >= _MIN_PREFIX_MATCH_LEN
            and first_root_key[:30] == dk[:30]
        )
        for dk in normalized_titles
    ):
        return min_lvl + 1
    return min_lvl


def _lookup_outline_key(
    pidx: int,
    k_full: str,
    k_strip: str,
    outline_lookup: dict[tuple[int, str], list[int]],
) -> tuple[int, str] | None:
    """Return the best matching (page_idx, key) in outline_lookup, preferring exact full key."""
    if k_full and (pidx, k_full) in outline_lookup:
        return (pidx, k_full)
    if k_strip and (pidx, k_strip) in outline_lookup:
        return (pidx, k_strip)
    return None


def apply_hybrid_heading_hierarchy(
    pages: list[dict[str, Any]],
    *,
    pdf_outline: Sequence[Mapping[str, Any]] | Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Assign deterministic H1..H6 heading levels in place across Hybrid document pages."""
    headings: list[dict[str, Any]] = []
    page_set: set[int] = set()
    for page in pages:
        if not isinstance(page, dict) or type(page.get("page_idx")) is not int:
            continue
        pidx = page["page_idx"]
        page_set.add(pidx)
        blocks = page.get("blocks")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype not in {"doc_title", "paragraph_title"}:
                continue
            text = _block_plain_text(block)
            headings.append(
                {
                    "page_idx": pidx,
                    "block": block,
                    "type": btype,
                    "text": text,
                    "line_height": _block_line_height(block),
                    "k_full": _normalize_title_key(text),
                    "k_strip": _normalize_title_key(_strip_heading_number_prefix(text)),
                }
            )

    doc_title_keys = {item["k_full"] for item in headings if item["type"] == "doc_title" and item["k_full"]}
    roman_section_count = sum(
        1
        for item in headings
        if item["type"] == "paragraph_title" and _ROMAN_HEADING_RE.match(item["text"].strip()) is not None
    )
    has_roman_sections = roman_section_count >= 2

    cleaned_outline = _strip_concatenated_child_suffixes(_coerce_outline_items(pdf_outline))
    base_lvl = compute_outline_base_level(cleaned_outline, doc_title_keys)
    in_range_outline = [entry for entry in cleaned_outline if entry.page_idx in page_set]

    outline_lookup: dict[tuple[int, str], list[int]] = {}
    for entry in in_range_outline:
        if entry.level < base_lvl:
            continue
        target_lvl = min(6, max(2, 2 + (entry.level - base_lvl)))
        k_full = _normalize_title_key(entry.title)
        k_strip = _normalize_title_key(_strip_heading_number_prefix(entry.title))
        if k_full:
            outline_lookup.setdefault((entry.page_idx, k_full), []).append(target_lvl)
        if k_strip and k_strip != k_full:
            outline_lookup.setdefault((entry.page_idx, k_strip), []).append(target_lvl)

    # Pre-count matching paragraph titles per outline key for duplicate-title disambiguation.
    heading_key_counts: Counter[tuple[int, str]] = Counter()
    for item in headings:
        if item["type"] != "paragraph_title":
            continue
        matched_key = _lookup_outline_key(item["page_idx"], item["k_full"], item["k_strip"], outline_lookup)
        if matched_key is not None:
            heading_key_counts[matched_key] += 1

    para_headings = [item for item in headings if item["type"] == "paragraph_title"]
    has_any_numbering = any(
        _infer_numbering_level(item["text"], has_roman_sections=has_roman_sections) is not None for item in para_headings
    )
    use_allcaps = False
    if not in_range_outline and not has_any_numbering:
        caps_items = [item for item in para_headings if _is_all_caps_heading(item["text"])]
        mixed_items = [item for item in para_headings if not _is_all_caps_heading(item["text"])]
        if len(caps_items) >= 2 and len(mixed_items) >= 2:
            mean_caps_h = statistics.fmean(item["line_height"] for item in caps_items)
            mean_mixed_h = statistics.fmean(item["line_height"] for item in mixed_items)
            if mean_mixed_h > 0 and mean_caps_h >= _ALLCAPS_HEIGHT_RATIO * mean_mixed_h:
                use_allcaps = True

    key_positions: Counter[tuple[int, str]] = Counter()
    by_source: Counter[str] = Counter()
    seen_caps = False
    prev_level: int | None = None
    clamped_skips = 0

    for item in headings:
        block = item["block"]
        if item["type"] == "doc_title":
            level = 1
            source = "doc_title"
        else:
            num_level = _infer_numbering_level(item["text"], has_roman_sections=has_roman_sections)
            matched_key = _lookup_outline_key(item["page_idx"], item["k_full"], item["k_strip"], outline_lookup)
            if matched_key is not None:
                pos = key_positions[matched_key]
                key_positions[matched_key] += 1
            else:
                pos = 0

            if num_level is not None:
                level = num_level
                if has_roman_sections and num_level == 4 and _IEEE_SUBSUB_RE.match(item["text"].strip()) is not None:
                    cap = min(4, prev_level + 1) if prev_level is not None else 2
                    if level > cap:
                        level = cap
                        clamped_skips += 1
                source = "numbering"
            elif matched_key is not None:
                levels = outline_lookup[matched_key]
                count = heading_key_counts[matched_key]
                if count == len(levels):
                    level = levels[pos]
                elif count < len(levels):
                    level = min(levels)
                else:
                    level = levels[min(pos, len(levels) - 1)]
                if prev_level is not None and level > prev_level + 1:
                    level = prev_level + 1
                    clamped_skips += 1
                source = "outline"
            elif use_allcaps:
                if _is_all_caps_heading(item["text"]):
                    level = 2
                    seen_caps = True
                else:
                    level = 3 if seen_caps else 2
                source = "allcaps"
            else:
                level = 2
                source = "default"

        block["level"] = level
        prev_level = level
        by_source[source] += 1

    return {
        "heading_count": len(headings),
        "by_source": dict(by_source),
        "outline_base_level": base_lvl,
        "clamped_skips": clamped_skips,
        "used_allcaps_tier": use_allcaps,
    }


__all__ = ["apply_hybrid_heading_hierarchy", "compute_outline_base_level"]
