"""Deterministic Stage 1B document-level role and container profiling for Hybrid PDF reconstruction."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from ...content.spans import inline_span_plain_text
from ...geometry import normalize_bbox
from ...schema import BlockType
from .roles import _free, _pitch
from .views import Block, Pages

_CAP_STRICT = re.compile(
    r"^(?:(?:Extended Data|Supplementary)\s+)?(?:Fig(?:ure)?\.?|Table)\s+(?:[A-Z]\.)?\d+[a-z]?\s*[:.|](?:\s|$)",
    re.IGNORECASE,
)

_MIN_SHADED_WIDTH = 0.08
_MIN_SHADED_HEIGHT = 0.025
_MAX_SHADED_AREA = 0.65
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


def _normalize_container_rect(bbox: tuple[float, float, float, float], pw: float, ph: float) -> list[float] | None:
    """Normalize PDF-point container bbox to clamped top-left [0, 1] coordinates."""
    if pw <= 0 or ph <= 0:
        return None
    bx0, by0, bx1, by1 = bbox
    nx0 = max(0.0, min(1.0, min(bx0, bx1) / pw))
    ny0 = max(0.0, min(1.0, min(by0, by1) / ph))
    nx1 = max(0.0, min(1.0, max(bx0, bx1) / pw))
    ny1 = max(0.0, min(1.0, max(by0, by1) / ph))
    w = nx1 - nx0
    h = ny1 - ny0
    area = w * h
    if w < _MIN_SHADED_WIDTH or h < _MIN_SHADED_HEIGHT or area >= _MAX_SHADED_AREA:
        return None
    return [round(nx0, 6), round(ny0, 6), round(nx1, 6), round(ny1, 6)]


def extract_shaded_container_rects(pdf_doc: Any, page_indices: Iterable[int]) -> dict[int, list[list[float]]]:
    """Extract non-white shaded container rectangles per PDF page via DocVortex PDFDocument API."""
    containers: dict[int, list[list[float]]] = {}
    for page_idx in page_indices:
        pw, ph = pdf_doc.page_size(page_idx)
        if pw <= 0 or ph <= 0:
            continue
        rects: list[list[float]] = []
        for path_info in pdf_doc.get_page_path_infos(page_idx):
            if not getattr(path_info, "fill_visible", False):
                continue
            rgba = getattr(path_info, "fill_rgba", None)
            if rgba is None or len(rgba) != 4:
                continue
            r, g, b, a = rgba
            # Exclude transparent, white/near-white page backgrounds, and solid dark ink shapes.
            if a <= 0 or min(r, g, b) >= 248 or max(r, g, b) <= 120:
                continue
            norm = _normalize_container_rect(path_info.bbox, pw, ph)
            if norm is not None:
                rects.append(norm)
        if rects:
            containers[int(page_idx)] = rects
    return containers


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
    occurrences: dict[str, list[tuple[int, float, float, float, str]]] = defaultdict(list)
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
            if 4 <= len(masked) <= 120:
                occurrences[(masked, zone)].append((page_idx, bbox[0], bbox[1], bbox[3], zone))

    bands: list[dict[str, Any]] = []
    for (masked, zone), entries in occurrences.items():
        if len({e[0] for e in entries}) < 2:
            continue
        y0s = [e[2] for e in entries]
        y1s = [e[3] for e in entries]
        if max(y0s) - min(y0s) <= 0.025 and max(y1s) - min(y1s) <= 0.025:
            bands.append(
                {
                    "masked_text": masked,
                    "zone": zone,
                    "min_x0": min(e[1] for e in entries),
                    "min_y0": min(y0s),
                    "max_y1": max(y1s),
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

    bands = _detect_repeating_margin_bands(pages) if body_pitch is not None else []
    containers = page_containers or {}

    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue

        # Signal 1: Cross-page repeating header/footer bands + same-band 1-line propagation.
        if bands:
            for block in blocks:
                if not _can_reclassify_text(block):
                    continue
                bbox = normalize_bbox(block.get("bbox"))
                if not bbox:
                    continue
                masked = _mask_digits(_safe_text(block))
                line_count = len(block.get("lines") or [])
                matched_zone: str | None = None
                reason: str | None = None
                for band in bands:
                    rmt = band["masked_text"]
                    if masked == rmt:
                        matched_zone = band["zone"]
                        reason = "repeating_band_exact"
                        break
                    if (
                        line_count == 1
                        and abs(bbox[1] - band["min_y0"]) <= 0.01
                        and abs(bbox[3] - band["max_y1"]) <= 0.01
                        and abs(bbox[0] - band["min_x0"]) <= 0.03
                    ):
                        matched_zone = band["zone"]
                        reason = "repeating_band_1line"
                        break
                if matched_zone is not None and reason is not None:
                    new_type = BlockType.HEADER if matched_zone == "header" else BlockType.FOOTER
                    block["type"] = new_type
                    reclassified.append({"id": f"{page_idx}/{block['index']}", "new_type": new_type, "reason": reason})
                    continue

                for band in bands:
                    rmt = band["masked_text"]
                    if band["zone"] == "footer" and len(rmt) >= 12 and (masked.endswith(rmt) or masked.startswith(rmt)):
                        swallowed_footers.append(f"{page_idx}/{block['index']}")
                        break

        # Signal 3: Native PDF non-white shaded container boxes (top banners as header; body panels isolated as text).
        page_rects = containers.get(page_idx)
        if page_rects:
            for block in blocks:
                if not _can_reclassify_text(block):
                    continue
                bbox = normalize_bbox(block.get("bbox"))
                if not bbox or not _is_enclosed_by_any(bbox, page_rects):
                    continue
                if bbox[3] <= 0.12:
                    block["type"] = BlockType.HEADER
                    reclassified.append(
                        {"id": f"{page_idx}/{block['index']}", "new_type": BlockType.HEADER, "reason": "shaded_container"}
                    )
                else:
                    # Keep body shaded containers visible as text while isolating them from body paragraph merging.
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

    return {
        "reclassified": reclassified,
        "isolated": isolated,
        "visual_labels": visual_labels,
        "swallowed_footers": swallowed_footers,
        "repeating_bands": bands,
    }


__all__ = [
    "apply_stage1b_roles",
    "extract_shaded_container_rects",
]
