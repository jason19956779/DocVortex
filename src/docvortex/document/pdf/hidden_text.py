"""Deterministic PDF hidden-text, prompt-injection, and bookmark outline scanner."""

from __future__ import annotations

import ctypes
import math
import re
from io import BytesIO
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

PDF_AUDIT_EXTENSION = "docvortex_pdf_audit"

_MIN_ANOMALY_CHARS = 15
_MAX_SNIPPET_LEN = 180
_WHITE_CHANNEL_MIN = 245
_DARK_FILL_MAX_LUMINANCE = 0.85
_DARK_FILL_MIN_ALPHA = 51
_MICRO_FONT_MAX_PT = 1.2
_OCR_BACKDROP_IMG_RATIO = 0.65
_OCR_BACKDROP_INV_RATIO = 0.65
_IMAGE_INV_RATIO = 0.85
_MAX_CONTRAST_PROBES_PER_PAGE = 16
_PUBLISHER_STAMP_RE = re.compile(r"^Vol[.:]+\(\d+\)$", re.IGNORECASE)
_INVISIBLE_RENDER_MODES = frozenset({3, 7})
_FILL_RENDER_MODES = frozenset({0, 2, 4, 6})
_STROKE_RENDER_MODES = frozenset({1, 2, 5, 6})

HiddenTextReason = Literal["white_on_white", "invisible_render_mode", "micro_font", "overpainted_text"]
_RGBA = tuple[int, int, int, int]
_Rect = tuple[float, float, float, float]


class HiddenTextAnomalyRecord(BaseModel):
    """Per-page summary record for a detected hidden-text anomaly."""

    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1)
    reason: HiddenTextReason
    char_count: int = Field(ge=1)
    snippet: str = Field(min_length=1, max_length=_MAX_SNIPPET_LEN)


class PdfOutlineEntry(BaseModel):
    """Flattened PDF /Outlines bookmark entry anchored to a 0-based page index."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    level: int = Field(ge=0)
    page_idx: int = Field(ge=0)


def _rect_area(rect: _Rect) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def _rects_intersect(a: _Rect, b: _Rect) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _union_rect(a: _Rect | None, b: _Rect | None) -> _Rect | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _format_snippet(chunks: list[str]) -> str:
    collapsed = " ".join("".join(chunks).split())
    if not collapsed:
        return "<non-printable>"
    if len(collapsed) <= _MAX_SNIPPET_LEN:
        return collapsed
    return collapsed[: _MAX_SNIPPET_LEN - 3].rstrip() + "..."


def _is_near_white(rgba: _RGBA) -> bool:
    return rgba[0] >= _WHITE_CHANNEL_MIN and rgba[1] >= _WHITE_CHANNEL_MIN and rgba[2] >= _WHITE_CHANNEL_MIN


def _is_invisible_paint(mode: int, fill_rgba: _RGBA | None, stroke_rgba: _RGBA | None) -> bool:
    if mode in _INVISIBLE_RENDER_MODES:
        return True
    if mode in {0, 4}:
        return fill_rgba is not None and fill_rgba[3] == 0
    if mode in {1, 5}:
        return stroke_rgba is not None and stroke_rgba[3] == 0
    if mode in {2, 6}:
        return fill_rgba is not None and stroke_rgba is not None and fill_rgba[3] == 0 and stroke_rgba[3] == 0
    return False


def _is_white_paint(mode: int, fill_rgba: _RGBA | None, stroke_rgba: _RGBA | None) -> bool:
    active: list[_RGBA] = []
    if mode in _FILL_RENDER_MODES and fill_rgba is not None and fill_rgba[3] > 0:
        active.append(fill_rgba)
    if mode in _STROKE_RENDER_MODES and stroke_rgba is not None and stroke_rgba[3] > 0:
        active.append(stroke_rgba)
    return bool(active) and all(_is_near_white(rgba) for rgba in active)


def _ctm_scale(matrix: tuple[float, float, float, float, float, float]) -> float:
    scale = math.hypot(matrix[2], matrix[3])
    if not math.isfinite(scale) or scale <= 0.0:
        scale = math.hypot(matrix[0], matrix[1])
    return scale if math.isfinite(scale) and scale > 0.0 else 1.0


def _path_visual_bbox(
    member: Any,
    page_bbox: _Rect,
    rotation: int,
) -> _Rect | None:
    from pypdfium2 import raw

    from .native_coordinates import _transform_drawing_point
    from .native_objects import (
        _clip_object_visual_bbox,
        _read_raw_path_subpaths,
        _transform_object_bbox,
        _transform_path_subpath,
    )

    subpaths = _read_raw_path_subpaths(member.raw)
    points: list[tuple[float, float]] = []
    for subpath in subpaths:
        transformed = _transform_path_subpath(subpath, member.matrix, page_bbox, rotation)
        points.extend(transformed.points)
    if points and all(math.isfinite(coord) for point in points for coord in point):
        bbox: _Rect = (
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        )
        return _clip_object_visual_bbox(bbox, member.clip, page_bbox, rotation)

    values = [ctypes.c_float() for _ in range(4)]
    if not raw.FPDFPageObj_GetBounds(member.raw, *(ctypes.byref(value) for value in values)):
        return None
    raw_bounds = (values[0].value, values[1].value, values[2].value, values[3].value)
    if not all(math.isfinite(v) for v in raw_bounds):
        return None
    bbox = _transform_object_bbox(
        raw_bounds,
        lambda point: _transform_drawing_point(
            (
                member.parent_matrix[0] * point[0] + member.parent_matrix[2] * point[1] + member.parent_matrix[4],
                member.parent_matrix[1] * point[0] + member.parent_matrix[3] * point[1] + member.parent_matrix[5],
            ),
            page_bbox,
            rotation,
        ),
    )
    return _clip_object_visual_bbox(bbox, member.clip, page_bbox, rotation)


def _patch_has_dark_background(
    page: Any,
    span_bbox: _Rect,
    page_size: tuple[float, float],
    text_obj: Any | None,
) -> bool:
    """Confirm via local pixel rendering whether white text sits on a dark background."""
    import numpy as np

    from .drawing_visibility import DrawingIsolationError, hide_drawings, render_source_patch
    from .marked_visibility import _pixel_crop

    page_w, page_h = page_size
    if page_w <= 0 or page_h <= 0:
        return False
    norm_box = (
        max(0.0, min(1.0, span_bbox[0] / page_w)),
        max(0.0, min(1.0, span_bbox[1] / page_h)),
        max(0.0, min(1.0, span_bbox[2] / page_w)),
        max(0.0, min(1.0, span_bbox[3] / page_h)),
    )
    if norm_box[2] <= norm_box[0] or norm_box[3] <= norm_box[1]:
        return False
    crop = _pixel_crop(norm_box, page_size, 2.0)
    if crop is None:
        return False

    def _sample() -> bool:
        with render_source_patch(page, 2.0, crop) as patch, patch.convert("RGB") as rgb:
            arr = np.asarray(rgb, dtype=np.float32)
        if arr.size == 0:
            return False
        lum = arr.mean(axis=2) / 255.0
        return float(np.percentile(lum, 10)) < _DARK_FILL_MAX_LUMINANCE

    if text_obj is not None:
        try:
            with hide_drawings([text_obj]):
                return _sample()
        except (OSError, ValueError, RuntimeError, DrawingIsolationError):
            pass
    try:
        return _sample()
    except Exception:
        return False


def _scan_page_anomalies(
    page: Any,
    page_idx: int,
    pdf_reader: Any,
) -> list[HiddenTextAnomalyRecord]:
    from pypdfium2 import raw

    from .native_coordinates import (
        _char_visual_bbox_from_pdfium,
        _drawing_page_size,
        _normalize_pdf_page_bbox,
    )
    from .native_objects import (
        _clip_object_visual_bbox,
        _get_raw_object_rgba,
        _image_bbox_from_matrix,
        _text_object_visibility,
        _walk_clipped_objects,
    )
    from .text_occlusion import exclude_fully_overpainted_text

    frame = _normalize_pdf_page_bbox(page.get_bbox())
    rotation = page.get_rotation()
    page_w, page_h = _drawing_page_size(frame, rotation)
    page_area = max(1.0, page_w * page_h)

    text_styles: dict[int, tuple[Any, int, _RGBA | None, _RGBA | None, float]] = {}
    image_rects: list[_Rect] = []
    dark_fill_rects: list[_Rect] = []
    ambiguous_fill_rects: list[_Rect] = []

    for member in _walk_clipped_objects(page):
        kind = raw.FPDFPageObj_GetType(member.raw)
        if kind == raw.FPDF_PAGEOBJ_TEXT:
            addr = ctypes.cast(member.raw, ctypes.c_void_p).value
            if addr is not None:
                mode = int(raw.FPDFTextObj_GetTextRenderMode(member.raw))
                fill_rgba = _get_raw_object_rgba(member.raw, raw.FPDFPageObj_GetFillColor)
                stroke_rgba = _get_raw_object_rgba(member.raw, raw.FPDFPageObj_GetStrokeColor)
                text_styles[addr] = (member.raw, mode, fill_rgba, stroke_rgba, _ctm_scale(member.matrix))
        elif kind == raw.FPDF_PAGEOBJ_IMAGE:
            img_box = _image_bbox_from_matrix(member.matrix, frame, rotation)
            if img_box is not None:
                clipped = _clip_object_visual_bbox(img_box, member.clip, frame, rotation)
                if clipped is not None:
                    image_rects.append(clipped)
        elif kind == raw.FPDF_PAGEOBJ_PATH:
            fill_mode, stroke_mode = ctypes.c_int(), ctypes.c_int()
            if not raw.FPDFPath_GetDrawMode(member.raw, ctypes.byref(fill_mode), ctypes.byref(stroke_mode)):
                continue
            if not fill_mode.value:
                continue
            path_box = _path_visual_bbox(member, frame, rotation)
            if path_box is None:
                continue
            fill_rgba = _get_raw_object_rgba(member.raw, raw.FPDFPageObj_GetFillColor)
            if fill_rgba is None or 0 < fill_rgba[3] <= _DARK_FILL_MIN_ALPHA:
                ambiguous_fill_rects.append(path_box)
            elif fill_rgba[3] > _DARK_FILL_MIN_ALPHA:
                lum = (fill_rgba[0] + fill_rgba[1] + fill_rgba[2]) / (3.0 * 255.0)
                if lum < _DARK_FILL_MAX_LUMINANCE:
                    dark_fill_rects.append(path_box)
        elif kind == raw.FPDF_PAGEOBJ_SHADING:
            shd_box = _path_visual_bbox(member, frame, rotation)
            if shd_box is not None:
                ambiguous_fill_rects.append(shd_box)

    before_vis = _text_object_visibility(page, frame, rotation)
    after_vis = exclude_fully_overpainted_text(
        page,
        frame,
        rotation,
        before_vis,
        lambda: pdf_reader.pages[page_idx] if pdf_reader is not None and page_idx < len(pdf_reader.pages) else None,
    )
    overpainted_addrs = {
        addr for addr, (visible, _) in before_vis.items() if visible and not after_vis.get(addr, (False, None))[0]
    }

    img_area_ratio = sum(_rect_area(rect) for rect in image_rects) / page_area
    has_ocr_backdrop = bool(image_rects) and img_area_ratio >= _OCR_BACKDROP_IMG_RATIO

    tot_non_ws = 0
    inv_non_ws = 0
    inv_chunks: list[str] = []
    ovp_non_ws = 0
    ovp_chunks: list[str] = []
    micro_non_ws = 0
    micro_chunks: list[str] = []

    # Group characters into contiguous text-object spans for publisher-stamp & contrast filtering.
    white_spans: list[tuple[int | None, Any | None, list[str], int, _Rect | None]] = []
    current_white_addr: int | None = None
    current_white_obj: Any | None = None
    current_white_chars: list[str] = []
    current_white_non_ws = 0
    current_white_bbox: _Rect | None = None

    def _flush_white_span() -> None:
        nonlocal current_white_addr, current_white_obj, current_white_chars, current_white_non_ws, current_white_bbox
        if current_white_chars:
            white_spans.append(
                (
                    current_white_addr,
                    current_white_obj,
                    current_white_chars,
                    current_white_non_ws,
                    current_white_bbox,
                )
            )
        current_white_addr = None
        current_white_obj = None
        current_white_chars = []
        current_white_non_ws = 0
        current_white_bbox = None

    textpage = page.get_textpage()
    try:
        char_count = max(0, int(textpage.count_chars()))
        for idx in range(char_count):
            codepoint = int(raw.FPDFText_GetUnicode(textpage.raw, idx))
            if codepoint == 0:
                continue
            ch = chr(codepoint)
            is_non_ws = not ch.isspace()
            if is_non_ws:
                tot_non_ws += 1

            text_obj = raw.FPDFText_GetTextObject(textpage.raw, idx)
            addr = ctypes.cast(text_obj, ctypes.c_void_p).value if text_obj else None
            style = text_styles.get(addr) if addr is not None else None
            if style is not None:
                obj_handle, mode, fill_rgba, stroke_rgba, ctm_scale = style
            else:
                obj_handle = text_obj or None
                mode = int(raw.FPDFTextObj_GetTextRenderMode(text_obj)) if text_obj else 0
                fill_rgba = None
                stroke_rgba = None
                ctm_scale = 1.0

            invisible = _is_invisible_paint(mode, fill_rgba, stroke_rgba)
            if invisible:
                _flush_white_span()
                inv_chunks.append(ch)
                if is_non_ws:
                    inv_non_ws += 1
                continue

            if addr is not None and addr in overpainted_addrs:
                _flush_white_span()
                ovp_chunks.append(ch)
                if is_non_ws:
                    ovp_non_ws += 1
                continue

            if text_obj:
                nominal_pt = float(raw.FPDFText_GetFontSize(textpage.raw, idx))
                effective_pt = nominal_pt * ctm_scale
                if 0.0 <= effective_pt < _MICRO_FONT_MAX_PT:
                    micro_chunks.append(ch)
                    if is_non_ws:
                        micro_non_ws += 1

            if _is_white_paint(mode, fill_rgba, stroke_rgba):
                left, right, bottom, top = (
                    ctypes.c_double(),
                    ctypes.c_double(),
                    ctypes.c_double(),
                    ctypes.c_double(),
                )
                char_bbox: _Rect | None = None
                if raw.FPDFText_GetCharBox(
                    textpage.raw,
                    idx,
                    ctypes.byref(left),
                    ctypes.byref(right),
                    ctypes.byref(bottom),
                    ctypes.byref(top),
                ):
                    char_bbox = _char_visual_bbox_from_pdfium(left.value, right.value, bottom.value, top.value, frame, rotation)
                if char_bbox is None:
                    loose = raw.FS_RECTF()
                    if raw.FPDFText_GetLooseCharBox(textpage.raw, idx, ctypes.byref(loose)):
                        char_bbox = _char_visual_bbox_from_pdfium(
                            float(loose.left), float(loose.right), float(loose.bottom), float(loose.top), frame, rotation
                        )
                if addr != current_white_addr and current_white_chars:
                    _flush_white_span()
                current_white_addr = addr
                current_white_obj = obj_handle
                current_white_chars.append(ch)
                if is_non_ws:
                    current_white_non_ws += 1
                current_white_bbox = _union_rect(current_white_bbox, char_bbox)
            else:
                _flush_white_span()

        _flush_white_span()
    finally:
        textpage.close()

    white_non_ws = 0
    white_chunks: list[str] = []
    contrast_probes = 0
    for _, span_obj, span_chars, span_non_ws, span_bbox in white_spans:
        span_text = "".join(span_chars).strip()
        if not span_text or span_non_ws == 0:
            continue
        if _PUBLISHER_STAMP_RE.match(span_text):
            continue
        if span_bbox is not None:
            if any(_rects_intersect(span_bbox, rect) for rect in image_rects):
                continue
            if any(_rects_intersect(span_bbox, rect) for rect in dark_fill_rects):
                continue
            if (
                ambiguous_fill_rects
                and contrast_probes < _MAX_CONTRAST_PROBES_PER_PAGE
                and any(_rects_intersect(span_bbox, rect) for rect in ambiguous_fill_rects)
            ):
                contrast_probes += 1
                if _patch_has_dark_background(page, span_bbox, (page_w, page_h), span_obj):
                    continue
        white_non_ws += span_non_ws
        white_chunks.extend(span_chars)

    anomalies: list[HiddenTextAnomalyRecord] = []
    page_num = page_idx + 1

    inv_ratio = inv_non_ws / max(1, tot_non_ws)
    suppressed_inv = (has_ocr_backdrop and inv_ratio >= _OCR_BACKDROP_INV_RATIO) or (
        bool(image_rects) and inv_ratio >= _IMAGE_INV_RATIO
    )
    if not suppressed_inv and inv_non_ws >= _MIN_ANOMALY_CHARS:
        anomalies.append(
            HiddenTextAnomalyRecord(
                page=page_num,
                reason="invisible_render_mode",
                char_count=inv_non_ws,
                snippet=_format_snippet(inv_chunks),
            )
        )

    collapsed_white = "".join(white_chunks).strip()
    if white_non_ws >= _MIN_ANOMALY_CHARS and not _PUBLISHER_STAMP_RE.match(collapsed_white):
        anomalies.append(
            HiddenTextAnomalyRecord(
                page=page_num,
                reason="white_on_white",
                char_count=white_non_ws,
                snippet=_format_snippet(white_chunks),
            )
        )

    if micro_non_ws >= _MIN_ANOMALY_CHARS:
        anomalies.append(
            HiddenTextAnomalyRecord(
                page=page_num,
                reason="micro_font",
                char_count=micro_non_ws,
                snippet=_format_snippet(micro_chunks),
            )
        )

    ovp_ratio = ovp_non_ws / max(1, tot_non_ws)
    suppressed_ovp = (has_ocr_backdrop and ovp_ratio >= _OCR_BACKDROP_INV_RATIO) or (
        bool(image_rects) and ovp_ratio >= _IMAGE_INV_RATIO
    )
    if not suppressed_ovp and ovp_non_ws >= _MIN_ANOMALY_CHARS:
        anomalies.append(
            HiddenTextAnomalyRecord(
                page=page_num,
                reason="overpainted_text",
                char_count=ovp_non_ws,
                snippet=_format_snippet(ovp_chunks),
            )
        )

    return anomalies


def _safe_open_pdf_reader(pdf_bytes: bytes) -> Any:
    try:
        from pypdf import PdfReader

        return PdfReader(BytesIO(pdf_bytes))
    except Exception:
        return None


def _scan_pdf_with_page_count(pdf_bytes: bytes) -> tuple[int, list[HiddenTextAnomalyRecord]]:
    import pypdfium2 as pdfium

    from .pdfium import close_pdfium_child, close_pdfium_document, pdfium_guard

    reader = _safe_open_pdf_reader(pdf_bytes)
    anomalies: list[HiddenTextAnomalyRecord] = []
    pages_scanned = 0
    pdf_doc = None
    with pdfium_guard():
        try:
            pdf_doc = pdfium.PdfDocument(pdf_bytes)
            page_count = len(pdf_doc)
            for page_idx in range(page_count):
                page = None
                try:
                    page = pdf_doc[page_idx]
                    anomalies.extend(_scan_page_anomalies(page, page_idx, reader))
                    pages_scanned += 1
                except pdfium.PdfiumError as exc:
                    from loguru import logger

                    logger.warning("pdf_audit_page_skipped: page_idx={} error={}", page_idx, exc)
                finally:
                    close_pdfium_child(page)
        finally:
            close_pdfium_document(pdf_doc)
    return pages_scanned, anomalies


def detect_hidden_text_anomalies(pdf_bytes: bytes) -> list[HiddenTextAnomalyRecord]:
    """Deterministically inspect all PDF pages for suspicious hidden text anomalies."""
    _, anomalies = _scan_pdf_with_page_count(pdf_bytes)
    return anomalies


def _walk_outline_items(reader: Any, items: list[Any], level: int, entries: list[PdfOutlineEntry]) -> None:
    for item in items:
        if isinstance(item, list):
            _walk_outline_items(reader, item, level + 1, entries)
            continue
        try:
            raw_title = getattr(item, "title", None)
            title = " ".join(str(raw_title).split()) if raw_title is not None else ""
            if not title:
                continue
            page_idx = reader.get_destination_page_number(item)
            if type(page_idx) is not int or page_idx < 0:
                continue
            entries.append(PdfOutlineEntry(title=title, level=level, page_idx=page_idx))
        except Exception:
            continue


def extract_pdf_outline(pdf_bytes: bytes) -> list[PdfOutlineEntry]:
    """Extract PDF /Outlines bookmark hierarchy with 0-based target page indices."""
    reader = _safe_open_pdf_reader(pdf_bytes)
    if reader is None:
        return []
    try:
        outline = reader.outline
    except Exception:
        return []
    if not isinstance(outline, list):
        return []
    entries: list[PdfOutlineEntry] = []
    _walk_outline_items(reader, outline, 0, entries)
    return entries


def build_pdf_audit_extension(pdf_bytes: bytes) -> dict[str, JsonValue]:
    """Build the versioned `extensions['docvortex_pdf_audit']` payload for a PDF."""
    pages_scanned, anomalies = _scan_pdf_with_page_count(pdf_bytes)
    outline = extract_pdf_outline(pdf_bytes)
    return {
        "version": 1,
        "pages_scanned": pages_scanned,
        "hidden_text_anomalies": [record.model_dump(mode="json") for record in anomalies],
        "pdf_outline": [entry.model_dump(mode="json") for entry in outline],
    }


__all__ = [
    "PDF_AUDIT_EXTENSION",
    "HiddenTextAnomalyRecord",
    "HiddenTextReason",
    "PdfOutlineEntry",
    "build_pdf_audit_extension",
    "detect_hidden_text_anomalies",
    "extract_pdf_outline",
]
