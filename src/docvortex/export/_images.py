"""各导出入口共享的图片命名、冲突分配与引用改写。"""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

from ..assets import AssetStore, parse_image_data_uri_strict, validate_image_payload, validate_image_sidecar_path
from ..content.tree import iter_child_blocks
from ..foundation._pdf_layout import LAYOUT_EXTENSION
from ..schema import (
    AlgorithmBodyBlock,
    BlockBase,
    ChartBlock,
    ChartBodyBlock,
    CodeBlock,
    CodeBodyBlock,
    ImageBlock,
    ImageBodyBlock,
    ImagePayloadBlock,
    MiddleJson,
    TableBlock,
    TableBodyBlock,
)

_HTML_IMAGE_SOURCE_RE = re.compile(
    r"(?P<prefix><img\b(?:[^>\"']|\"[^\"]*\"|'[^']*')*?\s+src\s*=\s*)"
    r"(?:(?P<quote>[\"'])(?P<quoted>.*?)(?P=quote)|(?P<unquoted>[^\s>]+))",
    re.IGNORECASE | re.DOTALL,
)
_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "gif", "webp", "bmp", "tiff", "svg"})
ASSET_MANIFEST_EXTENSION = "docvortex_asset_manifest"


def _normalize_quarter_turn_angle(angle: Any) -> int:
    """Normalize visual block rotation angle to 0/90/180/270 without importing NumPy."""
    try:
        normalized_angle = int(float(angle or 0)) % 360
    except (TypeError, ValueError):
        return 0
    return normalized_angle if normalized_angle in {0, 90, 180, 270} else 0


def _resolve_manifest_pagination(container: object) -> dict[str, Any] | None:
    """Read optional long-page pagination metadata from layout or manifest extensions."""
    if not isinstance(container, dict):
        return None
    pagination = container.get("pagination")
    return deepcopy(pagination) if isinstance(pagination, dict) else None


def _resolve_manifest_render_options(layout_ext: object) -> tuple[int, bool, int]:
    """Read persisted PDF crop render parameters or fall back to DocVortex defaults."""
    if isinstance(layout_ext, dict):
        render = layout_ext.get("render")
        if isinstance(render, dict):
            dpi = render.get("dpi")
            auto_upscale = render.get("auto_upscale")
            max_upscale_dpi = render.get("max_upscale_dpi")
            if (
                type(dpi) is int
                and dpi > 0
                and type(auto_upscale) is bool
                and type(max_upscale_dpi) is int
                and max_upscale_dpi > 0
            ):
                return dpi, auto_upscale, max_upscale_dpi
    from ..document.pdf.raster import _resolve_render_options

    return _resolve_render_options(None, None, None)


def _layout_page_lookups(layout_ext: object) -> tuple[dict[int, dict[str, int]], dict[int, set[str]]]:
    rotations_by_page: dict[int, dict[str, int]] = {}
    non_crop_by_page: dict[int, set[str]] = {}
    if not isinstance(layout_ext, dict):
        return rotations_by_page, non_crop_by_page
    pages = layout_ext.get("pages")
    if not isinstance(pages, list):
        return rotations_by_page, non_crop_by_page
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx")
        if type(page_idx) is not int:
            continue
        rotations = page.get("image_rotations")
        if isinstance(rotations, dict):
            rotations_by_page[page_idx] = {str(key): int(val) for key, val in rotations.items() if type(val) is int}
        non_crops = page.get("non_crop_images")
        if isinstance(non_crops, list):
            non_crop_by_page[page_idx] = {str(item) for item in non_crops}
    return rotations_by_page, non_crop_by_page


def _register_image(
    assets: AssetStore,
    payload: bytes,
    extension: str,
    *,
    page_idx: int,
    owner: BlockBase,
    ordinal: int | None = None,
) -> str:
    """按原始页和视觉父块命名，冲突后缀独立于正文图片序号。"""
    extension = extension.lower().lstrip(".") or "jpg"
    if extension not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {extension}")
    validate_image_payload(payload, extension)
    if owner.index is None:
        raise ValueError("Image owner must have a block index")
    kind = str(owner.type)
    if ordinal is not None and kind != "image":
        kind += "_image"
    suffix = f"_{ordinal}" if ordinal is not None else ""
    stem = f"page_{page_idx}_{kind}_{owner.index}{suffix}"
    for attempt in range(10000):
        duplicate = f"_duplicate_{attempt}" if attempt else ""
        path = validate_image_sidecar_path(f"images/{stem}{duplicate}.{extension}")
        if path not in assets or assets[path] == payload:
            assets.add(path, payload)
            return path
    raise ValueError("Too many conflicting image assets")


def _materialize_markup(
    content: str,
    assets: AssetStore,
    *,
    page_idx: int,
    owner: BlockBase,
    asset_resolver: Callable[[str], bytes] | None,
) -> str:
    """按所有 img src 的出现顺序编号，仅替换图片引用的值。"""
    ordinal = 0

    def replace_source(match: re.Match[str]) -> str:
        """保留外链及原 HTML 属性，外链同样占用正文图片序号。"""
        nonlocal ordinal
        ordinal += 1
        group = "quoted" if match.group("quote") else "unquoted"
        source = html.unescape(match.group(group)).strip()
        if source.startswith("data:"):
            payload, extension = parse_image_data_uri_strict(source)
        elif re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", source) or asset_resolver is None:
            return match.group(0)
        else:
            safe_path = validate_image_sidecar_path(unquote(source))
            payload = asset_resolver(safe_path)
            extension = PurePosixPath(safe_path).suffix.lstrip(".")
        path = _register_image(assets, payload, extension, page_idx=page_idx, owner=owner, ordinal=ordinal)
        start, end = match.span(group)
        original = match.group(0)
        return original[: start - match.start()] + path + original[end - match.start() :]

    return _HTML_IMAGE_SOURCE_RE.sub(replace_source, content)


def _materialize_images(
    middle_json: MiddleJson,
    assets: AssetStore | None = None,
    *,
    image_resolver: Callable[[ImagePayloadBlock, int], tuple[bytes, str] | None] | None = None,
    asset_resolver: Callable[[str], bytes] | None = None,
) -> tuple[MiddleJson, AssetStore]:
    """先复制调用方文档，再在独占副本上完成素材命名和引用回填。"""
    return _materialize_owned_images(
        middle_json.model_copy(deep=True), assets, image_resolver=image_resolver, asset_resolver=asset_resolver
    )


def _materialize_owned_images(
    document: MiddleJson,
    assets: AssetStore | None = None,
    *,
    image_resolver: Callable[[ImagePayloadBlock, int], tuple[bytes, str] | None] | None = None,
    asset_resolver: Callable[[str], bytes] | None = None,
) -> tuple[MiddleJson, AssetStore]:
    """原地物化内部独占文档，始终复制素材索引；失败后的局部文档由调用方丢弃。"""
    result = assets.copy() if assets is not None else AssetStore()
    is_pdf = document.metadata.file_suffix == "pdf"
    manifest_assets: dict[str, dict[str, Any]] = {}
    existing_assets: dict[str, Any] = {}
    existing_manifest: Any = None
    layout_ext: Any = None
    rotations_by_page: dict[int, dict[str, int]] = {}
    non_crop_by_page: dict[int, set[str]] = {}
    dpi = 0
    auto_upscale = True
    max_upscale_dpi = 0
    if is_pdf:
        existing_manifest = document.extensions.get(ASSET_MANIFEST_EXTENSION)
        if isinstance(existing_manifest, dict) and existing_manifest.get("version") == 1:
            raw_existing = existing_manifest.get("assets")
            if isinstance(raw_existing, dict):
                existing_assets = raw_existing
        layout_ext = document.extensions.get(LAYOUT_EXTENSION)
        dpi, auto_upscale, max_upscale_dpi = _resolve_manifest_render_options(layout_ext)
        rotations_by_page, non_crop_by_page = _layout_page_lookups(layout_ext)

    for page in document.pages:
        pending = [(block, block) for block in reversed(page.blocks)]
        while pending:
            block, owner = pending.pop()
            if isinstance(block, (CodeBlock, CodeBodyBlock, AlgorithmBodyBlock)):
                continue
            if isinstance(block, (ImageBlock, TableBlock, ChartBlock)):
                owner = block
            if isinstance(block, ImagePayloadBlock):
                resolved = None
                if image_resolver is not None:
                    resolved = image_resolver(block, page.page_idx)
                elif block.image_base64 is not None:
                    resolved = parse_image_data_uri_strict(block.image_base64)
                if resolved is not None:
                    payload, extension = resolved
                    block.image_path = _register_image(result, payload, extension, page_idx=page.page_idx, owner=owner)
                    block.image_base64 = None
                    block.image_url = None
                elif image_resolver is None and block.image_path and block.image_path in result:
                    block.image_url = None
                if is_pdf and block.image_path and block.image_path in result and block.image_path not in manifest_assets:
                    payload = result[block.image_path]
                    digest = hashlib.sha256(payload).hexdigest()
                    existing_entry = existing_assets.get(block.image_path)
                    if (
                        isinstance(existing_entry, dict)
                        and existing_entry.get("kind") in {"pdf_crop", "non_crop"}
                        and existing_entry.get("sha256") == digest
                        and existing_entry.get("bytes") == len(payload)
                    ):
                        manifest_assets[block.image_path] = deepcopy(existing_entry)
                    else:
                        ext = PurePosixPath(block.image_path).suffix.lstrip(".").lower()
                        crop_bbox = block.bbox if block.bbox is not None else owner.bbox
                        non_crop_set = non_crop_by_page.get(page.page_idx, set())
                        is_pdf_crop = (
                            ext in {"jpg", "jpeg"}
                            and crop_bbox is not None
                            and (block.index is None or str(block.index) not in non_crop_set)
                            and (owner.index is None or str(owner.index) not in non_crop_set)
                        )
                        if is_pdf_crop:
                            assert crop_bbox is not None
                            rot_map = rotations_by_page.get(page.page_idx, {})
                            raw_angle = rot_map.get(str(block.index), rot_map.get(str(owner.index), 0))
                            angle = _normalize_quarter_turn_angle(raw_angle)
                            manifest_assets[block.image_path] = {
                                "kind": "pdf_crop",
                                "sha256": digest,
                                "bytes": len(payload),
                                "page_idx": page.page_idx,
                                "block_type": str(owner.type),
                                "bbox": [float(coord) for coord in crop_bbox],
                                "angle": angle,
                                "dpi": dpi,
                                "auto_upscale": auto_upscale,
                                "max_upscale_dpi": max_upscale_dpi,
                            }
                        else:
                            manifest_assets[block.image_path] = {
                                "kind": "non_crop",
                                "sha256": digest,
                                "bytes": len(payload),
                            }
                elif is_pdf and block.image_path and block.image_path not in manifest_assets:
                    existing_entry = existing_assets.get(block.image_path)
                    if isinstance(existing_entry, dict):
                        manifest_assets[block.image_path] = deepcopy(existing_entry)
            if isinstance(block, (ImageBodyBlock, TableBodyBlock, ChartBodyBlock)):
                block.content = _materialize_markup(
                    block.content, result, page_idx=page.page_idx, owner=owner, asset_resolver=asset_resolver
                )
            pending.extend((child, owner) for child in reversed(list(iter_child_blocks(block))))
    if is_pdf:
        for path, payload in result.items():
            if path in manifest_assets:
                continue
            digest = hashlib.sha256(payload).hexdigest()
            existing_entry = existing_assets.get(path)
            if (
                isinstance(existing_entry, dict)
                and existing_entry.get("kind") in {"pdf_crop", "non_crop"}
                and existing_entry.get("sha256") == digest
                and existing_entry.get("bytes") == len(payload)
            ):
                manifest_assets[path] = deepcopy(existing_entry)
            else:
                manifest_assets[path] = {"kind": "non_crop", "sha256": digest, "bytes": len(payload)}
        if manifest_assets or ASSET_MANIFEST_EXTENSION in document.extensions:
            manifest_payload: dict[str, Any] = {
                "version": 1,
                "assets": dict(sorted(manifest_assets.items())),
            }
            pagination_meta = _resolve_manifest_pagination(layout_ext)
            if pagination_meta is None:
                pagination_meta = _resolve_manifest_pagination(existing_manifest)
            if pagination_meta is not None:
                manifest_payload["pagination"] = pagination_meta
            document.extensions[ASSET_MANIFEST_EXTENSION] = manifest_payload
    return document, result


def attach_pdf_asset_manifest(middle_json: MiddleJson) -> None:
    """Populate `extensions['docvortex_asset_manifest']` on an in-memory PDF MiddleJson without mutating pages."""
    if middle_json.metadata.file_suffix != "pdf":
        return
    materialized, _ = _materialize_images(middle_json)
    if ASSET_MANIFEST_EXTENSION in materialized.extensions:
        middle_json.extensions[ASSET_MANIFEST_EXTENSION] = materialized.extensions[ASSET_MANIFEST_EXTENSION]
