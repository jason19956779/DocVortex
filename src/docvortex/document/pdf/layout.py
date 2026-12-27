"""PDF 块级布局所需的可移植页面几何扩展，不保存原生句柄。"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from copy import deepcopy
from statistics import median
from typing import TYPE_CHECKING, Any

from ...foundation._pdf_layout import LAYOUT_EXTENSION, normalize_layout_dimensions, round_layout_dimension
from ...result import Diagnostic
from ...schema import MiddleJson

if TYPE_CHECKING:
    from ._document import PDFDocument

_ASSET_MANIFEST_EXTENSION = "docvortex_asset_manifest"
_MIN_SHADED_WIDTH = 0.08
_MIN_SHADED_HEIGHT = 0.025
_MAX_SHADED_AREA = 0.65

Record = dict[str, Any]
LABEL = re.compile(r"(?:ExtendedData|Supplementary)?Fig(?:ure)?\.?((?:[A-Z]\.)?\d+[a-z]?)[|:.]", re.IGNORECASE)
MAX_OFFSET = 0.035
MIN_GAP = 0.003


def _asset_page_idx(path: str, entry: object) -> int | None:
    if isinstance(entry, dict) and type(entry.get("page_idx")) is int:
        return entry["page_idx"]
    if path.startswith("images/page_"):
        rest = path[len("images/page_") :]
        head, _, _ = rest.partition("_")
        if head.isdecimal():
            return int(head)
    return None


def remap_layout_geometry(extension: dict, page_indices: list[int] | None) -> dict:
    """复制局部页几何并映射为源页号，保留空白页与图片方向字段。"""
    copied = deepcopy(extension)
    if page_indices:
        for page in copied["pages"]:
            local_idx = page["page_idx"]
            if not 0 <= local_idx < len(page_indices):
                raise ValueError(f"Layout page_idx={local_idx} is outside page_index_map")
            page["page_idx"] = page_indices[local_idx]
    normalize_layout_dimensions(copied)
    return copied


def merge_layout_extensions(previous: dict, current: dict, current_page_indices: list[int] | None = None) -> dict:
    """合并同源批次几何；重复页以后一批为准，其余产品扩展必须一致。"""
    left, right = deepcopy(previous), deepcopy(current)
    left_layout, right_layout = left.pop(LAYOUT_EXTENSION, None), right.pop(LAYOUT_EXTENSION, None)
    left_manifest, right_manifest = left.pop(_ASSET_MANIFEST_EXTENSION, None), right.pop(_ASSET_MANIFEST_EXTENSION, None)
    if json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True):
        raise ValueError("Incompatible document extensions")
    layouts = [item for item in (left_layout, right_layout) if item is not None]
    if layouts:
        pages = {}
        render = None
        pagination = None
        for layout in layouts:
            if not isinstance(layout, dict) or type(layout.get("version")) is not int or layout["version"] != 1:
                raise ValueError("Unsupported layout extension in batch")
            if isinstance(layout.get("render"), dict):
                render = deepcopy(layout["render"])
            if isinstance(layout.get("pagination"), dict):
                pagination = deepcopy(layout["pagination"])
            if layout is right_layout and current_page_indices is not None:
                for idx in current_page_indices:
                    pages.pop(idx, None)
            for page in layout["pages"]:
                if layout is not right_layout or current_page_indices is None or page["page_idx"] in current_page_indices:
                    pages[page["page_idx"]] = page
        if right_layout is None and current_page_indices is not None:
            for idx in current_page_indices:
                pages.pop(idx, None)
        merged_layout = {"version": 1, "pages": [pages[idx] for idx in sorted(pages)]}
        if render is not None:
            merged_layout["render"] = render
        if pagination is not None:
            merged_layout["pagination"] = pagination
        left[LAYOUT_EXTENSION] = merged_layout
        normalize_layout_dimensions(left[LAYOUT_EXTENSION])
    manifests = [item for item in (left_manifest, right_manifest) if item is not None]
    if manifests:
        merged_assets: dict[str, Any] = {}
        manifest_pagination = None
        current_set = set(current_page_indices) if current_page_indices is not None else None
        for manifest in manifests:
            if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("assets"), dict):
                raise ValueError("Unsupported asset manifest extension in batch")
            if isinstance(manifest.get("pagination"), dict):
                manifest_pagination = deepcopy(manifest["pagination"])
            if manifest is right_manifest and current_set is not None:
                merged_assets = {
                    path: entry for path, entry in merged_assets.items() if _asset_page_idx(path, entry) not in current_set
                }
            for path, entry in manifest["assets"].items():
                page_idx = _asset_page_idx(path, entry)
                if manifest is not right_manifest or current_set is None or page_idx in current_set:
                    merged_assets[path] = deepcopy(entry)
        if right_manifest is None and current_set is not None:
            merged_assets = {
                path: entry for path, entry in merged_assets.items() if _asset_page_idx(path, entry) not in current_set
            }
        if merged_assets:
            merged_manifest: dict[str, Any] = {"version": 1, "assets": dict(sorted(merged_assets.items()))}
            if manifest_pagination is not None:
                merged_manifest["pagination"] = manifest_pagination
            left[_ASSET_MANIFEST_EXTENSION] = merged_manifest
    return left


def extract_layout_geometry(document: PDFDocument, page_indices: list[int] | None) -> tuple[dict, tuple[Diagnostic, ...]]:
    """记录已选页面的可见尺寸，并把局部页号映射回源文档页号。"""
    indices = list(range(document.page_count)) if page_indices is None else page_indices
    pages: list[dict] = []
    diagnostics: list[Diagnostic] = []
    for local_index, page_index in enumerate(indices):
        try:
            raw_width, raw_height = document.page_size(local_index)
            width = round_layout_dimension(raw_width)
            height = round_layout_dimension(raw_height)
            if not width or not height:
                raise ValueError("page dimensions must round to positive integer points")
        except Exception as exc:
            diagnostics.append(Diagnostic("pdf_layout_geometry_unavailable", f"page_idx={page_index}: {exc}", page_index))
            continue
        pages.append({"page_idx": page_index, "width_pt": width, "height_pt": height})
    return {"version": 1, "pages": pages}, tuple(diagnostics)


def read_layout_geometry(middle: MiddleJson) -> dict[int, tuple[int, int]]:
    """严格读取扩展并验证全部输出页的尺寸及顶层定位，不猜测历史页尺寸。"""
    extension = middle.extensions.get(LAYOUT_EXTENSION)
    if not isinstance(extension, dict):
        raise ValueError(f"Missing extensions.{LAYOUT_EXTENSION}; reparse the source PDF")
    if type(extension.get("version")) is not int or extension["version"] != 1:
        raise ValueError(f"Unsupported {LAYOUT_EXTENSION} version")
    pages = extension.get("pages")
    if not isinstance(pages, list):
        raise ValueError(f"{LAYOUT_EXTENSION}.pages must be a list")
    sizes: dict[int, tuple[int, int]] = {}
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError("Layout page geometry must be an object")
        page_idx = page.get("page_idx")
        if type(page_idx) is not int or page_idx < 0 or page_idx in sizes:
            raise ValueError(f"Invalid or duplicate layout page_idx={page_idx}")
        width = round_layout_dimension(page.get("width_pt"))
        height = round_layout_dimension(page.get("height_pt"))
        if not width or not height:
            raise ValueError(f"Invalid layout page dimensions: page_idx={page_idx}")
        sizes[page_idx] = (width, height)
        rotations = page.get("image_rotations", {})
        if not isinstance(rotations, dict) or any(
            not isinstance(key, str)
            or not key.isascii()
            or not key.isdecimal()
            or type(angle) is not int
            or angle not in (0, 90, 180, 270)
            for key, angle in rotations.items()
        ):
            raise ValueError(f"Invalid image rotations: page_idx={page_idx}")
    for page in middle.pages:
        if page.page_idx not in sizes:
            raise ValueError(f"Missing layout page dimensions: page_idx={page.page_idx}")
        for block in page.blocks:
            if block.bbox is None:
                raise ValueError(f"Missing layout bbox: page_idx={page.page_idx}, block_index={block.index}")
    return sizes


def attach_layout_render_options(
    extension: dict,
    *,
    dpi: int,
    auto_upscale: bool,
    max_upscale_dpi: int,
) -> None:
    """Persist the PDF raster render options used during visual crop extraction."""
    extension["render"] = {
        "dpi": int(dpi),
        "auto_upscale": bool(auto_upscale),
        "max_upscale_dpi": int(max_upscale_dpi),
    }


def attach_layout_pagination(extension: dict[str, Any], pagination: dict[str, Any]) -> None:
    """Persist long-page PDF pagination coordinate metadata on docvortex_layout."""
    extension["pagination"] = deepcopy(pagination)


def attach_layout_image_rotations(extension: dict, model_pages: list[list[dict]], page_indices: list[int] | None) -> None:
    """记录现有裁图转正时使用的角度，使原布局能恢复图片方向而不复制素材。"""
    from .constants import MODEL_JSON_VISUAL_BLOCK_TYPES

    geometry_pages = {page["page_idx"]: page for page in extension["pages"]}
    indices = list(range(len(model_pages))) if page_indices is None else page_indices
    for page_idx, blocks in zip(indices, model_pages, strict=True):
        rotations = {
            str(index): block["angle"]
            for index, block in enumerate(blocks)
            if block.get("type") in MODEL_JSON_VISUAL_BLOCK_TYPES
            and block.get("image_base64")
            and block.get("angle") in (90, 180, 270)
        }
        non_crop_images = [
            str(index)
            for index, block in enumerate(blocks)
            if block.get("type") in MODEL_JSON_VISUAL_BLOCK_TYPES
            and (block.get("_native_image_ready") or block.get("_pdf_structure", {}).get("image_ready"))
            and block.get("image_base64")
        ]
        if page_idx in geometry_pages:
            if rotations:
                geometry_pages[page_idx]["image_rotations"] = rotations
            if non_crop_images:
                geometry_pages[page_idx]["non_crop_images"] = non_crop_images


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


def _valid_caption_box(box: list[float]) -> bool:
    return len(box) == 4 and all(math.isfinite(n) and 0 <= n <= 1 for n in box) and box[0] < box[2] and box[1] < box[3]


def _caption_rows(ink: list[Record]) -> list[list[Record]]:
    tolerance = median(g["box"][3] - g["box"][1] for g in ink) * 0.45
    rows: list[list[Record]] = []
    for g in sorted(ink, key=lambda g: (g["baseline"], g["box"][0], g["id"])):
        if not rows or g["baseline"] - rows[-1][0]["baseline"] > tolerance:
            rows.append([])
        rows[-1].append(g)
    return [sorted(row, key=lambda g: (g["box"][0], g["id"])) for row in rows]


def _caption_corridors(ink: list[Record], start: float, end: float) -> list[tuple[float, float]]:
    """Complement of the union of all ink projections, including short and last lines."""
    gaps: list[tuple[float, float]] = []
    edge = start
    for g in sorted(ink, key=lambda g: g["box"][0]):
        x, _, right, _ = g["box"]
        if x - edge >= MIN_GAP:
            gaps.append((edge, x))
        edge = max(edge, right)
    return [(a, b) for a, b in gaps if start < a < b < end]


def _evaluate_caption_cut(rows: list[list[Record]], cut: float, start: float) -> Record:
    columns = [[[g for g in row if (g["box"][0] >= cut) == right] for row in rows] for right in (False, True)]
    labels: list[str] = []
    for col in columns:
        text = "".join(g["char"] for g in col[0])
        label = LABEL.match(text)
        if not label or len(LABEL.findall(text)) != 1 or label.end() == len(text):
            return {"reason": "missing_or_ambiguous_label"}
        labels.append(label[1].casefold())
    if labels[0] == labels[1]:
        return {"reason": "same_label"}
    for col, edge in zip(columns, (start, cut), strict=True):
        first = col[0][0]["box"][0]
        if abs(first - edge) > 0.025 or not any(row and abs(row[0]["box"][0] - first) < 0.006 for row in col[1:]):
            return {"reason": "unconfirmed_line_start"}
    return {"reason": "supported", "labels": labels, "members": [[g["id"] for row in col for g in row] for col in columns]}


def plan_caption_split(case: Record) -> Record:
    """Choose only a unique, ink-free corridor supported by independent label starts."""
    ink = case["ink"]
    left, right, caption = case["boxes"]
    result: Record = {"cut": None, "candidates": [], "rows": []}
    if not all(_valid_caption_box(b) for b in case["boxes"]) or not ink or case.get("incomplete"):
        return {**result, "reason": "missing_geometry"}
    if len({g["id"] for g in ink}) != len(ink) or any(
        not _valid_caption_box(g["box"])
        or not 0 <= g["baseline"] <= 1
        or not g["char"].strip()
        or not caption[0] <= (g["box"][0] + g["box"][2]) / 2 <= caption[2]
        or not caption[1] <= (g["box"][1] + g["box"][3]) / 2 <= caption[3]
        for g in ink
    ):
        return {**result, "reason": "invalid_ink"}
    rows = _caption_rows(ink)
    result["rows"] = [[min(g["box"][1] for g in row), max(g["box"][3] for g in row)] for row in rows]
    if not (
        0 <= right[0] - left[2] <= 0.06
        and abs(left[3] - right[3]) <= 0.025
        and 0 <= caption[1] - max(left[3], right[3]) <= 0.03
        and caption[0] <= (left[0] + left[2]) / 2 < (right[0] + right[2]) / 2 <= caption[2]
    ):
        return {**result, "reason": "unrelated_visuals"}
    visual = (left[2] + right[0]) / 2
    for a, b in _caption_corridors(ink, caption[0], caption[2]):
        mid = (a + b) / 2
        if abs(mid - visual) > MAX_OFFSET:
            continue
        # Preserve a safe existing cut. Otherwise use the center of the free interval.
        cut = visual if a + MIN_GAP / 2 <= visual <= b - MIN_GAP / 2 else mid
        result["candidates"].append({"gap": [a, b], "cut": cut, **_evaluate_caption_cut(rows, cut, caption[0])})
    supported = [c for c in result["candidates"] if c["reason"] == "supported"]
    if len(supported) != 1:
        return {**result, "reason": "ambiguous" if supported else "no_supported_gap"}
    best = supported[0]
    return {**result, "cut": best["cut"], "members": best["members"], "labels": best["labels"], "reason": "two_labels"}


__all__ = [
    "LAYOUT_EXTENSION",
    "extract_layout_geometry",
    "extract_shaded_container_rects",
    "attach_layout_image_rotations",
    "attach_layout_pagination",
    "attach_layout_render_options",
    "plan_caption_split",
    "remap_layout_geometry",
    "merge_layout_extensions",
    "read_layout_geometry",
]
