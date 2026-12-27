"""Deterministic Stage 1B document-level role and container profiling for Hybrid PDF reconstruction."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any

from ...content.spans import inline_span_plain_text
from ...document.pdf.layout import (
    _MAX_SHADED_AREA,
    _MIN_SHADED_HEIGHT,
    _MIN_SHADED_WIDTH,
    extract_shaded_container_rects,
)
from ...geometry import normalize_bbox
from ...schema import BlockType
from .roles import _free, _pitch
from .views import Block, Pages

_CAP_STRICT = re.compile(
    r"^(?:(?:Extended Data|Supplementary)\s+)?(?:Fig(?:ure)?\.?|Table)\s+"
    r"(?:(?:[A-Z]+|[0-9]+)[.\-\u2013])?\d+[a-z]?\s*[:.|](?:\s|$)",
    re.IGNORECASE,
)
_BAND_TOKEN_RE = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_CALLOUT_PREFIX_RE = re.compile(
    r"^(?:box|theorem|lemma|definition|proposition|corollary|remark|note|tip|warning|abstract|tl;?\s*dr)\s*[:.\-\d]",
    re.IGNORECASE,
)
_FUZZY_HEADER_EXCLUDE_RE = re.compile(
    r"^(?:table|tab\.?|fig(?:ure)?\.?|box|chapter|section|appendix|item)\s+#",
    re.IGNORECASE,
)
_PURE_INT_MARKER_RE = re.compile(r"^\d{1,3}$")
_NUMERIC_CITATION_BRACKET_RE = re.compile(r"^\[\s*(\d+(?:\s*[-\u2013,]\s*\d+)*)\s*\]$")
_MATH_PRE_OP_RE = re.compile(r"(?:[=<>\u2264\u2265\u2208\u2209\u2286\u2282\u00d7+\-^_]|\\in|\bin)\s*$")
_VAR_DEF_HEADING_RE = re.compile(r"^[a-z]\s*=")
_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_TABLE_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_TABLE_CELL_RE = re.compile(r"<t[dh]\b", re.IGNORECASE)
_TABLE_FORBIDDEN_TAG_RE = re.compile(r"<(?:br|p|eq)\b", re.IGNORECASE)
_NUMBERED_TABLE_CAPTION_RE = re.compile(r"^(?:Table|Tab\.?)\s+\d", re.IGNORECASE)
_COLOPHON_CODE_SYNTAX_RE = re.compile(r"[{}]|=>|```|\b(?:def|class|import|function|return|SELECT)\s")
_COLOPHON_SIGNALS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:Library of Congress Cataloging-in-Publication|British Library Cataloguing)\b", re.IGNORECASE),
    re.compile(r"\bISBN(?:-1[03])?[\s:]+\d[\d\-X]{8,}", re.IGNORECASE),
    re.compile(
        r"\b(?:Printed in the United States|All rights reserved|Copyright\s*©|Acquiring Editor:|"
        r"Production Editor:|Editorial Assistant:|Typesetter:|University Press|Publications,\s*Inc\.)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:\d{2}\s+){3,}10\s+9\s+8\s+7\s+6\s+5\s+4\s+3\s+2\s+1\b"),
)


def _demote_colophon_code_blocks(pages: Pages) -> list[str]:
    """Demote publisher colophon / CIP catalog records misclassified as fenced txt code blocks."""
    demoted: list[str] = []
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for block in blocks:
            if (
                not isinstance(block, dict)
                or block.get("type") != BlockType.CODE
                or block.get("sub_type") == "algorithm"
                or block.get("guess_lang") not in {None, "", "txt", "text", "unknown"}
                or not _free(block)
            ):
                continue
            content = block.get("content")
            if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
                continue
            body = content[0]
            raw = body.get("content")
            if body.get("type") != "code_body" or not isinstance(raw, str) or not raw.strip():
                continue
            if _COLOPHON_CODE_SYNTAX_RE.search(raw) is not None:
                continue
            if sum(1 for pat in _COLOPHON_SIGNALS if pat.search(raw) is not None) < 2:
                continue
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            block["type"] = BlockType.TEXT
            block.pop("sub_type", None)
            block.pop("guess_lang", None)
            block.pop("language", None)
            block["content"] = [{"type": "text", "content": "\n\n".join(lines), "styles": []}]
            block["_stage1b_isolated"] = True
            demoted.append(f"{page_idx}/{block.get('index')}")
    return demoted


def _unwrap_citation_inline_equations(pages: Pages) -> list[str]:
    """Convert numeric citation brackets falsely typed as equation_inline (e.g. [32], [40-45]) back to text."""
    unwrapped: list[str] = []
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for block in blocks:
            content = block.get("content") if isinstance(block, dict) else None
            if not isinstance(content, list):
                continue
            for idx, span in enumerate(content):
                if not isinstance(span, dict) or span.get("type") != "equation_inline":
                    continue
                raw = str(span.get("content") or "").strip()
                m = _NUMERIC_CITATION_BRACKET_RE.fullmatch(raw)
                if m is None:
                    continue
                nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
                if not nums or nums[0] < 1 or not all(a < b for a, b in zip(nums, nums[1:])):
                    continue
                prev_text = ""
                if idx > 0 and isinstance(content[idx - 1], dict) and content[idx - 1].get("type") == "text":
                    prev_text = str(content[idx - 1].get("content") or "")
                if prev_text and _MATH_PRE_OP_RE.search(prev_text):
                    continue
                content[idx] = {"type": "text", "content": raw, "styles": []}
                if (
                    idx > 0
                    and isinstance(content[idx - 1], dict)
                    and content[idx - 1].get("type") == "text"
                    and not content[idx - 1].get("styles")
                ):
                    prev_str = str(content[idx - 1].get("content") or "")
                    if prev_str.endswith("  "):
                        content[idx - 1]["content"] = prev_str.rstrip(" ") + " "
                if (
                    idx + 1 < len(content)
                    and isinstance(content[idx + 1], dict)
                    and content[idx + 1].get("type") == "text"
                    and not content[idx + 1].get("styles")
                ):
                    next_str = str(content[idx + 1].get("content") or "")
                    if len(next_str) >= 2 and next_str[0] == " " and next_str[1] in ".,;:!?)":
                        content[idx + 1]["content"] = next_str[1:]
                unwrapped.append(f"{page_idx}/{block.get('index')}:{raw}")
    return unwrapped


def _demote_spurious_single_cell_prose_tables(pages: Pages) -> list[str]:
    """Demote 1x1 HTML tables holding an incomplete prose sentence (no <br>/<p>/<table>/<eq>, unnumbered caption)."""
    demoted: list[str] = []
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        new_blocks: list[Block] = []
        changed = False
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != BlockType.TABLE or not _free(block):
                new_blocks.append(block)
                continue
            content = block.get("content")
            if not isinstance(content, list):
                new_blocks.append(block)
                continue
            tb_item = next((c for c in content if isinstance(c, dict) and c.get("type") == "table_body"), None)
            if tb_item is None or not isinstance(tb_item.get("content"), str):
                new_blocks.append(block)
                continue
            raw_html = tb_item["content"]
            if (
                len(_TABLE_OPEN_RE.findall(raw_html)) != 1
                or len(_TABLE_TR_RE.findall(raw_html)) != 1
                or len(_TABLE_CELL_RE.findall(raw_html)) != 1
                or _TABLE_FORBIDDEN_TAG_RE.search(raw_html) is not None
            ):
                new_blocks.append(block)
                continue
            cell_text = html.unescape(re.sub(r"<[^>]+>", "", raw_html)).strip()
            if (
                len(cell_text) < 20
                or len(cell_text.split()) < 4
                or cell_text.endswith((".", "?", "!", ":"))
            ):
                new_blocks.append(block)
                continue
            cap_item = next((c for c in content if isinstance(c, dict) and c.get("type") == "table_caption"), None)
            if cap_item is not None:
                cap_plain = _safe_text(cap_item)
                if cap_plain and _NUMBERED_TABLE_CAPTION_RE.match(cap_plain):
                    new_blocks.append(block)
                    continue
            if cap_item is not None:
                new_blocks.append(
                    {
                        "type": BlockType.PARAGRAPH_TITLE,
                        "index": cap_item.get("index", block.get("index")),
                        "bbox": cap_item.get("bbox", block.get("bbox")),
                        "content": cap_item.get("content", []),
                    }
                )
            text_bbox = tb_item.get("bbox") or block.get("bbox")
            demoted_blk: Block = {
                "type": BlockType.TEXT,
                "index": block.get("index"),
                "bbox": text_bbox,
                "content": [{"type": "text", "content": cell_text, "styles": []}],
                "lines": [{"bbox": text_bbox}] if text_bbox else [],
            }
            new_blocks.append(demoted_blk)
            demoted.append(f"{page_idx}/{block.get('index')}")
            changed = True
        if changed:
            page["blocks"] = new_blocks
    return demoted


def _prepend_marker_to_text_block(block: Block, marker_num: int, marker_x0: float) -> None:
    """Prepend a reclaimed numeric marker to a text block's first span and expand its left bbox."""
    prefix = f"{marker_num} "
    content = block.get("content")
    if isinstance(content, list) and content and isinstance(content[0], dict) and content[0].get("type") == "text":
        content[0]["content"] = prefix + str(content[0].get("content") or "")
    elif isinstance(content, list):
        content.insert(0, {"type": "text", "content": prefix, "styles": []})
    else:
        block["content"] = [{"type": "text", "content": prefix, "styles": []}]
    bbox = block.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        bbox[0] = min(float(bbox[0]), marker_x0)


def _reclaim_sequential_page_number_markers(pages: Pages) -> list[str]:
    """Reclaim page_number blocks that are actually sequential endnote/list markers beside text blocks."""
    reclaimed: list[str] = []
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        to_remove: set[int] = set()
        for idx, pb in enumerate(blocks):
            if not isinstance(pb, dict) or pb.get("type") != BlockType.PAGE_NUMBER:
                continue
            raw = _safe_text(pb).strip()
            if not _PURE_INT_MARKER_RE.match(raw):
                continue
            num = int(raw)
            if not (1 <= num <= 999):
                continue
            pb_box = normalize_bbox(pb.get("bbox"))
            if not pb_box:
                continue
            # Find same-baseline TEXT block immediately to the right of the marker.
            target: tuple[Block, list[float]] | None = None
            for tb in blocks:
                if not isinstance(tb, dict) or tb.get("type") != BlockType.TEXT:
                    continue
                tb_box = normalize_bbox(tb.get("bbox"))
                if (
                    tb_box
                    and abs(tb_box[1] - pb_box[1]) <= 0.008
                    and 0.0 <= tb_box[0] - pb_box[2] <= 0.05
                    and tb_box[2] > pb_box[2]
                ):
                    target = (tb, tb_box)
                    break
            if target is None:
                continue
            tb, tb_box = target
            next_prefixes = (f"{num + 1} ", f"{num + 1}.")
            prev_prefixes = (f"{num - 1} ", f"{num - 1}.") if num > 1 else ()
            corroborated = False
            for nb in blocks:
                if nb is tb or not isinstance(nb, dict) or nb.get("type") != BlockType.TEXT:
                    continue
                nb_box = normalize_bbox(nb.get("bbox"))
                if not nb_box or abs(nb_box[0] - pb_box[0]) > 0.02:
                    continue
                nb_text = _safe_text(nb).lstrip()
                if nb_box[1] >= tb_box[1] and nb_text.startswith(next_prefixes):
                    corroborated = True
                    break
                if prev_prefixes and nb_box[3] <= pb_box[1] + 0.01 and nb_text.startswith(prev_prefixes):
                    corroborated = True
                    break
            if corroborated:
                _prepend_marker_to_text_block(tb, num, pb_box[0])
                to_remove.add(idx)
                reclaimed.append(f"{page_idx}/{pb.get('index', idx)}")
        if to_remove:
            page["blocks"] = [b for i, b in enumerate(blocks) if i not in to_remove]
    return reclaimed


def _in_margin_zone(bbox: list[float], zone: str) -> bool:
    """Return True when block bbox lies inside the vertical margin zone of the band."""
    return (zone == "header" and bbox[3] <= 0.12) or (zone == "footer" and bbox[1] >= 0.80)


def _band_1line_corroborated(bbox: list[float], text: str, masked: str, band: dict[str, Any]) -> bool:
    """Require lexical overlap or extreme-margin anchor evidence for 1-line propagation."""
    zone = band["zone"]
    if not _in_margin_zone(bbox, zone):
        return False
    tokens = set(_BAND_TOKEN_RE.findall(masked))
    band_tokens = set(_BAND_TOKEN_RE.findall(band["masked_text"]))
    if tokens and (tokens & band_tokens):
        return True
    in_extreme = (zone == "header" and bbox[3] <= 0.09) or (zone == "footer" and bbox[1] >= 0.88)
    if not in_extreme:
        return False
    if len(masked) <= 16:
        return True
    return "#" in masked and len(masked) <= 72 and not text.strip().endswith((".", "?", "!"))


_BARE_DOMAIN_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+/?$",
    re.IGNORECASE,
)


def _is_narrow_top_badge(block: Block, bbox: list[float], txt: str) -> bool:
    """Return True for a narrow single-line journal badge (e.g. 'RESEARCH ARTICLE') in top margin."""
    stripped = txt.strip()
    if not stripped or len(block.get("lines") or []) > 1 or (bbox[2] - bbox[0]) >= 0.35:
        return False
    if stripped.endswith((".", "?", "!")):
        return False
    return _CALLOUT_PREFIX_RE.match(stripped) is None


def _is_side_margin_url_badge(block: Block, bbox: list[float]) -> bool:
    """Return True for a narrow side-margin bare domain/URL hyperlink badge (e.g. 'Annals.org')."""
    if (bbox[2] - bbox[0]) >= 0.15 or not (bbox[0] >= 0.80 or bbox[2] <= 0.20):
        return False
    content = block.get("content")
    if not isinstance(content, list) or len(content) != 1:
        return False
    span = content[0]
    if not isinstance(span, dict) or span.get("type") != "hyperlink":
        return False
    label = inline_span_plain_text([span]).strip()
    return bool(label and _BARE_DOMAIN_URL_RE.fullmatch(label))

_MIN_SHADED_OVERLAP = 0.85


def _safe_text(block: Block) -> str:
    """Extract plain text from a block safely without mutating spans."""
    content = block.get("content")
    if not isinstance(content, list):
        return ""
    spans = [span for span in content if isinstance(span, dict)]
    if not spans:
        return ""
    return inline_span_plain_text(spans).strip()


def _mask_digits(text: str) -> str:
    """Normalize whitespace and digits for cross-page running header/footer matching."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.strip().lower()))


def _is_enclosed_by_any(block_bbox: list[float], rects: list[list[float]]) -> bool:
    """Return True when >=85% of block area falls inside a candidate shaded container."""
    bx0, by0, bx1, by1 = block_bbox
    block_area = max((bx1 - bx0) * (by1 - by0), 1e-9)
    for rx0, ry0, rx1, ry1 in rects:
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < _MIN_SHADED_WIDTH or rh < _MIN_SHADED_HEIGHT or (rw * rh) >= _MAX_SHADED_AREA:
            continue
        ix0, iy0 = max(bx0, rx0), max(by0, ry0)
        ix1, iy1 = min(bx1, rx1), min(by1, ry1)
        if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) / block_area >= _MIN_SHADED_OVERLAP:
            return True
    return False


def _is_inside_visual(block_bbox: list[float], page_blocks: list[Block]) -> bool:
    """Return True when block center lies inside an image or chart bounding box."""
    cx = (block_bbox[0] + block_bbox[2]) / 2.0
    cy = (block_bbox[1] + block_bbox[3]) / 2.0
    tol = 0.005
    for other in page_blocks:
        if other.get("type") not in {BlockType.IMAGE, BlockType.CHART}:
            continue
        ob = normalize_bbox(other.get("bbox"))
        if ob and ob[0] - tol <= cx <= ob[2] + tol and ob[1] - tol <= cy <= ob[3] + tol:
            return True
    return False


def _detect_repeating_margin_bands(pages: Pages) -> list[dict[str, Any]]:
    """Identify cross-page repeating top/bottom header/footer bands."""
    if len(pages) < 2:
        return []
    occurrences: dict[tuple[str, str], list[tuple[int, float, float, float, str, Any]]] = defaultdict(list)
    for page in pages:
        page_idx = page.get("page_idx")
        if type(page_idx) is not int:
            continue
        for block in page.get("blocks") or []:
            bbox = normalize_bbox(block.get("bbox"))
            if not bbox:
                continue
            txt = _safe_text(block)
            if not txt:
                continue
            zone: str | None = None
            if bbox[3] <= 0.12:
                zone = "header"
            elif bbox[1] >= 0.80:
                zone = "footer"
            if zone is None:
                continue
            masked = _mask_digits(txt)
            if 4 <= len(masked) <= 260:
                occurrences[(masked, zone)].append((page_idx, bbox[0], bbox[1], bbox[3], zone, block.get("type")))

    bands: list[dict[str, Any]] = []
    singleton_keys: list[tuple[str, str]] = []
    for (masked, zone), entries in occurrences.items():
        page_count = len({e[0] for e in entries})
        if page_count < 2:
            singleton_keys.append((masked, zone))
            continue
        x0s = [e[1] for e in entries]
        y0s = [e[2] for e in entries]
        y1s = [e[3] for e in entries]
        x0_spread = max(x0s) - min(x0s)
        y0_spread = max(y0s) - min(y0s)
        y1s_spread = max(y1s) - min(y1s)
        has_chrome_instance = any(e[5] in {BlockType.HEADER, BlockType.FOOTER} for e in entries)
        tight_y = y0_spread <= 0.025 and y1s_spread <= 0.025
        scanned_jitter = (
            y0_spread <= 0.05
            and y1s_spread <= 0.05
            and x0_spread <= 0.03
            and (
                has_chrome_instance
                or (zone == "header" and max(y1s) <= 0.10)
                or (zone == "footer" and min(y0s) >= 0.88)
            )
        )
        if tight_y or scanned_jitter:
            bands.append(
                {
                    "masked_text": masked,
                    "zone": zone,
                    "min_x0": min(x0s),
                    "max_x0": max(x0s),
                    "min_y0": min(y0s),
                    "max_y0": max(y0s),
                    "min_y1": min(y1s),
                    "max_y1": max(y1s),
                    "page_count": page_count,
                    "has_chrome_instance": has_chrome_instance,
                    "fuzzy_variants": frozenset(),
                }
            )

    def _fuzzy_compatible(a: str, b: str) -> bool:
        if len(a) < 12 or len(b) < 12:
            return False
        if _FUZZY_HEADER_EXCLUDE_RE.match(a) or _FUZZY_HEADER_EXCLUDE_RE.match(b):
            return False
        max_len = max(len(a), len(b))
        if abs(len(a) - len(b)) > max(2, int(0.15 * max_len)):
            return False
        return SequenceMatcher(None, a, b).ratio() >= 0.85

    def _geom_ok(entries: list[tuple[int, float, float, float, str, Any]], zone: str) -> bool:
        if len({e[0] for e in entries}) < 2:
            return False
        x0s = [e[1] for e in entries]
        y0s = [e[2] for e in entries]
        y1s = [e[3] for e in entries]
        has_chrome = any(e[5] in {BlockType.HEADER, BlockType.FOOTER} for e in entries)
        return (
            (max(x0s) - min(x0s)) <= 0.04
            and (max(y0s) - min(y0s)) <= 0.05
            and (max(y1s) - min(y1s)) <= 0.05
            and (has_chrome or (zone == "header" and max(y1s) <= 0.10) or (zone == "footer" and min(y0s) >= 0.88))
        )

    # First attach qualifying singletons to an existing repeating band in the same zone.
    unmatched: list[tuple[str, str]] = []
    for key in singleton_keys:
        masked, zone = key
        entries = occurrences[key]
        attached = False
        for band in bands:
            if band["zone"] != zone or not _fuzzy_compatible(masked, band["masked_text"]):
                continue
            combined_x0 = [e[1] for e in entries] + [band["min_x0"], band["max_x0"]]
            combined_y0 = [e[2] for e in entries] + [band["min_y0"], band["max_y0"]]
            combined_y1 = [e[3] for e in entries] + [band["min_y1"], band["max_y1"]]
            has_chrome = band["has_chrome_instance"] or any(e[5] in {BlockType.HEADER, BlockType.FOOTER} for e in entries)
            if (
                (max(combined_x0) - min(combined_x0)) <= 0.04
                and (max(combined_y0) - min(combined_y0)) <= 0.05
                and (max(combined_y1) - min(combined_y1)) <= 0.05
                and (
                    has_chrome
                    or (zone == "header" and max(combined_y1) <= 0.10)
                    or (zone == "footer" and min(combined_y0) >= 0.88)
                )
            ):
                band["min_x0"] = min(combined_x0)
                band["max_x0"] = max(combined_x0)
                band["min_y0"] = min(combined_y0)
                band["max_y0"] = max(combined_y0)
                band["min_y1"] = min(combined_y1)
                band["max_y1"] = max(combined_y1)
                band["page_count"] += len({e[0] for e in entries})
                band["has_chrome_instance"] = has_chrome
                band["fuzzy_variants"] = band["fuzzy_variants"] | {masked}
                attached = True
                break
        if not attached:
            unmatched.append(key)

    # Greedily pair remaining OCR-typo singletons (e.g. "Causal" vs "Causa1") in the same zone.
    consumed: set[tuple[str, str]] = set()
    for i, key_a in enumerate(unmatched):
        if key_a in consumed:
            continue
        ma, za = key_a
        if len(ma) < 12 or _FUZZY_HEADER_EXCLUDE_RE.match(ma):
            continue
        cluster_keys = [key_a]
        cluster_entries = list(occurrences[key_a])
        for key_b in unmatched[i + 1 :]:
            if key_b in consumed:
                continue
            mb, zb = key_b
            if zb != za or not _fuzzy_compatible(ma, mb):
                continue
            candidate_entries = cluster_entries + occurrences[key_b]
            if _geom_ok(candidate_entries, za):
                cluster_keys.append(key_b)
                cluster_entries = candidate_entries
        if len(cluster_keys) >= 2 and _geom_ok(cluster_entries, za):
            consumed.update(cluster_keys)
            x0s = [e[1] for e in cluster_entries]
            y0s = [e[2] for e in cluster_entries]
            y1s = [e[3] for e in cluster_entries]
            bands.append(
                {
                    "masked_text": ma,
                    "zone": za,
                    "min_x0": min(x0s),
                    "max_x0": max(x0s),
                    "min_y0": min(y0s),
                    "max_y0": max(y0s),
                    "min_y1": min(y1s),
                    "max_y1": max(y1s),
                    "page_count": len({e[0] for e in cluster_entries}),
                    "has_chrome_instance": any(e[5] in {BlockType.HEADER, BlockType.FOOTER} for e in cluster_entries),
                    "fuzzy_variants": frozenset(k[0] for k in cluster_keys[1:]),
                }
            )
    return bands


def _can_reclassify_text(block: Block) -> bool:
    """Return True for free top-level text blocks safe to reclassify in scratch views."""
    return (
        isinstance(block, dict)
        and block.get("type") == BlockType.TEXT
        and "_pdf_structure" not in block
        and _free(block)
    )


def _can_reclassify_repeating_title(block: Block) -> bool:
    """Return True for free top-level paragraph titles eligible for exact repeating-band demotion."""
    return (
        isinstance(block, dict)
        and block.get("type") == BlockType.PARAGRAPH_TITLE
        and "_pdf_structure" not in block
        and _free(block)
    )


def apply_stage1b_roles(
    pages: Pages,
    *,
    body_pitch: float | None,
    page_containers: dict[int, list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Apply deterministic Stage 1B role & container isolation to scratch pre-merge pages."""
    reclassified: list[dict[str, Any]] = []
    isolated: list[dict[str, Any]] = []
    visual_labels: list[str] = []
    swallowed_footers: list[str] = []

    bands = _detect_repeating_margin_bands(pages)
    containers = page_containers or {}

    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue

        # Signal 1: Cross-page repeating header/footer bands + same-band 1-line propagation.
        if bands:
            for block in blocks:
                is_text = _can_reclassify_text(block)
                is_title = (not is_text) and _can_reclassify_repeating_title(block)
                if not is_text and not is_title:
                    continue
                bbox = normalize_bbox(block.get("bbox"))
                if not bbox:
                    continue
                raw_text = _safe_text(block)
                masked = _mask_digits(raw_text)
                line_count = len(block.get("lines") or [])
                matched_zone: str | None = None
                reason: str | None = None
                for band in bands:
                    rmt = band["masked_text"]
                    if not _in_margin_zone(bbox, band["zone"]):
                        continue
                    if masked == rmt or masked in band.get("fuzzy_variants", ()):
                        if is_title and not (
                            band["page_count"] >= 3 or (band["page_count"] >= 2 and band["has_chrome_instance"])
                        ):
                            continue
                        matched_zone = band["zone"]
                        reason = "repeating_band_exact" if masked == rmt else "repeating_band_fuzzy"
                        break
                    if (
                        is_text
                        and line_count == 1
                        and abs(bbox[1] - band["min_y0"]) <= 0.01
                        and abs(bbox[3] - band["max_y1"]) <= 0.01
                        and abs(bbox[0] - band["min_x0"]) <= 0.03
                        and _band_1line_corroborated(bbox, raw_text, masked, band)
                    ):
                        matched_zone = band["zone"]
                        reason = "repeating_band_1line"
                        break
                if matched_zone is not None and reason is not None:
                    new_type = BlockType.HEADER if matched_zone == "header" else BlockType.FOOTER
                    block["type"] = new_type
                    block.pop("level", None)
                    block.pop("continues_prev", None)
                    block.pop("continues_from", None)
                    reclassified.append({"id": f"{page_idx}/{block['index']}", "new_type": new_type, "reason": reason})
                    continue

                if is_text:
                    for band in bands:
                        rmt = band["masked_text"]
                        if band["zone"] == "footer" and len(rmt) >= 12 and (masked.endswith(rmt) or masked.startswith(rmt)):
                            swallowed_footers.append(f"{page_idx}/{block['index']}")
                            break

        # Side-margin bare domain/URL hyperlink badge (independent of vector shading).
        for block in blocks:
            if not _can_reclassify_text(block):
                continue
            bbox = normalize_bbox(block.get("bbox"))
            if bbox and _is_side_margin_url_badge(block, bbox):
                block["type"] = BlockType.FOOTER
                block.pop("level", None)
                block.pop("continues_prev", None)
                block.pop("continues_from", None)
                reclassified.append(
                    {
                        "id": f"{page_idx}/{block['index']}",
                        "new_type": BlockType.FOOTER,
                        "reason": "side_margin_url_badge",
                    }
                )

        # Signal 3: Native PDF non-white shaded container boxes (top banners as header; body panels isolated as text).
        page_rects = containers.get(page_idx)
        if page_rects:
            header_band_texts = {band["masked_text"] for band in bands if band["zone"] == "header"}
            for block in blocks:
                if not _can_reclassify_text(block):
                    continue
                bbox = normalize_bbox(block.get("bbox"))
                if not bbox or not _is_enclosed_by_any(bbox, page_rects):
                    continue
                txt = _safe_text(block)
                if bbox[3] <= 0.12 and (
                    _mask_digits(txt) in header_band_texts or _is_narrow_top_badge(block, bbox, txt)
                ):
                    block["type"] = BlockType.HEADER
                    block.pop("level", None)
                    block.pop("continues_prev", None)
                    block.pop("continues_from", None)
                    reclassified.append(
                        {"id": f"{page_idx}/{block['index']}", "new_type": BlockType.HEADER, "reason": "shaded_container"}
                    )
                else:
                    # Keep body and wide/multi-line top shaded containers visible while isolating them from body merges.
                    block["_stage1b_isolated"] = True
                    block["_caption_fragment"] = True
                    isolated.append({"id": f"{page_idx}/{block['index']}", "reason": "shaded_container"})

        # Signal 2: Visual containment & strict caption lead + pitch-matched right-column continuation.
        if body_pitch is not None:
            promoted_leads: list[Block] = []
            for block in blocks:
                if not _can_reclassify_text(block):
                    continue
                bbox = normalize_bbox(block.get("bbox"))
                if not bbox:
                    continue
                if _is_inside_visual(bbox, blocks):
                    # Preserve MiddleJson type == "text" while keeping diagram labels out of body linking.
                    block["_caption_fragment"] = True
                    visual_labels.append(f"{page_idx}/{block['index']}")
                    continue
                if _CAP_STRICT.match(_safe_text(block)):
                    # Keep strict captions visible as text while isolating them from body paragraph merging.
                    block["_stage1b_isolated"] = True
                    block["_caption_fragment"] = True
                    promoted_leads.append(block)
                    isolated.append({"id": f"{page_idx}/{block['index']}", "reason": "strict_caption_lead"})

            for lead in promoted_leads:
                lead_box = normalize_bbox(lead.get("bbox"))
                if not lead_box:
                    continue
                for other in blocks:
                    if not _can_reclassify_text(other):
                        continue
                    other_box = normalize_bbox(other.get("bbox"))
                    if not other_box:
                        continue
                    if (
                        0.0 <= other_box[0] - lead_box[2] <= 0.05
                        and abs(lead_box[1] - other_box[1]) <= 0.008
                        and other_box[3] <= lead_box[3] + 0.015
                    ):
                        other_pitch = _pitch(other)
                        if other_pitch is not None and other_pitch <= 0.96 * body_pitch:
                            other["_stage1b_isolated"] = True
                            other["_caption_fragment"] = True
                            isolated.append(
                                {"id": f"{page_idx}/{other['index']}", "reason": "strict_caption_continuation"}
                            )

    reclaimed_markers = _reclaim_sequential_page_number_markers(pages)
    unwrapped_citations = _unwrap_citation_inline_equations(pages)
    demoted_tables = _demote_spurious_single_cell_prose_tables(pages)
    demoted_colophon = _demote_colophon_code_blocks(pages)

    # Demote single-lowercase-letter variable definition lines misclassified as paragraph_title (e.g. "e=is the ...").
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for block in blocks:
            if not _can_reclassify_repeating_title(block):
                continue
            if _VAR_DEF_HEADING_RE.match(_safe_text(block)):
                block["type"] = BlockType.TEXT
                block.pop("level", None)
                reclassified.append(
                    {
                        "id": f"{page_idx}/{block.get('index')}",
                        "new_type": BlockType.TEXT,
                        "reason": "variable_def_not_heading",
                    }
                )

    return {
        "reclassified": reclassified,
        "isolated": isolated,
        "visual_labels": visual_labels,
        "swallowed_footers": swallowed_footers,
        "reclaimed_markers": reclaimed_markers,
        "unwrapped_citations": unwrapped_citations,
        "demoted_single_cell_tables": demoted_tables,
        "demoted_colophon_code": demoted_colophon,
        "repeating_bands": bands,
    }


__all__ = [
    "apply_stage1b_roles",
    "extract_shaded_container_rects",
]
