"""Deterministic PDF visual asset re-materialization with manifest integrity verification."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, Literal

from ..assets import parse_image_data_uri_strict, validate_image_sidecar_path
from ..content.tree import iter_child_blocks
from ..foundation._pdf_layout import LAYOUT_EXTENSION
from ..schema import (
    AlgorithmBodyBlock,
    BBox,
    ChartBlock,
    CodeBlock,
    CodeBodyBlock,
    ImageBlock,
    ImagePayloadBlock,
    MiddleJson,
    TableBlock,
)
from ._images import (
    ASSET_MANIFEST_EXTENSION,
    _layout_page_lookups,
    _normalize_quarter_turn_angle,
    _resolve_manifest_pagination,
    _resolve_manifest_render_options,
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CROP_ENTRY_KEYS = frozenset(
    {
        "kind",
        "sha256",
        "bytes",
        "page_idx",
        "block_type",
        "bbox",
        "angle",
        "dpi",
        "auto_upscale",
        "max_upscale_dpi",
    }
)
_NON_CROP_ENTRY_KEYS = frozenset({"kind", "sha256", "bytes"})


class AssetIntegrityError(ValueError):
    """Raised when rematerialized assets fail manifest presence or SHA-256 verification."""


@dataclass(frozen=True, slots=True)
class _CropSpec:
    path: str
    page_idx: int
    bbox: BBox
    angle: int
    dpi: int
    auto_upscale: bool
    max_upscale_dpi: int


def _validate_bbox(raw_bbox: object, path: str) -> BBox:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        raise AssetIntegrityError(f"Invalid manifest bbox for {path}")
    coords = tuple(raw_bbox)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in coords):
        raise AssetIntegrityError(f"Non-finite manifest bbox for {path}")
    return float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])


def _parse_manifest_entry(path: str, entry: object) -> tuple[Literal["pdf_crop", "non_crop"], _CropSpec | None]:
    if not isinstance(entry, dict):
        raise AssetIntegrityError(f"Invalid manifest entry for {path}")
    sha256 = entry.get("sha256")
    byte_count = entry.get("bytes")
    if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256) is None or type(byte_count) is not int or byte_count < 0:
        raise AssetIntegrityError(f"Malformed checksum fields in manifest for {path}")

    kind = entry.get("kind")
    if kind not in ("pdf_crop", "non_crop"):
        raise AssetIntegrityError(f"Invalid or missing manifest kind for {path}")

    if kind == "non_crop":
        if set(entry) != _NON_CROP_ENTRY_KEYS:
            raise AssetIntegrityError(f"Malformed non_crop manifest entry for {path}")
        return "non_crop", None

    if set(entry) != _CROP_ENTRY_KEYS:
        raise AssetIntegrityError(f"Malformed pdf_crop manifest entry for {path}")

    page_idx = entry.get("page_idx")
    block_type = entry.get("block_type")
    angle = entry.get("angle")
    dpi = entry.get("dpi")
    auto_upscale = entry.get("auto_upscale")
    max_upscale_dpi = entry.get("max_upscale_dpi")
    if (
        type(page_idx) is not int
        or page_idx < 0
        or not isinstance(block_type, str)
        or not block_type
        or type(angle) is not int
        or angle not in (0, 90, 180, 270)
        or type(dpi) is not int
        or dpi <= 0
        or type(auto_upscale) is not bool
        or type(max_upscale_dpi) is not int
        or max_upscale_dpi <= 0
    ):
        raise AssetIntegrityError(f"Malformed crop metadata in manifest for {path}")
    bbox = _validate_bbox(entry.get("bbox"), path)
    return "pdf_crop", _CropSpec(
        path=path,
        page_idx=page_idx,
        bbox=bbox,
        angle=angle,
        dpi=dpi,
        auto_upscale=auto_upscale,
        max_upscale_dpi=max_upscale_dpi,
    )


def _matches_stem(path: str, stem: str, ext: str | None) -> bool:
    if not path.startswith(stem):
        return False
    tail = path[len(stem) :]
    if ext is not None:
        if tail == f".{ext}":
            return True
        if tail.startswith("_duplicate_") and tail.endswith(f".{ext}"):
            return tail[len("_duplicate_") : -len(f".{ext}")].isdecimal()
        return False
    parsed_ext = PurePosixPath(path).suffix.lstrip(".").lower()
    if not parsed_ext:
        return False
    if tail == f".{parsed_ext}":
        return True
    if tail.startswith("_duplicate_") and tail.endswith(f".{parsed_ext}"):
        return tail[len("_duplicate_") : -len(f".{parsed_ext}")].isdecimal()
    return False


def _match_manifest_path_for_stem(
    manifest_assets: dict[str, Any],
    matched_paths: set[str],
    stem: str,
    *,
    ext: str | None = None,
    digest: str | None = None,
    byte_count: int | None = None,
) -> str | None:
    candidates = [path for path in sorted(manifest_assets) if path not in matched_paths and _matches_stem(path, stem, ext)]
    if not candidates:
        return None
    if digest is not None and byte_count is not None:
        for path in candidates:
            entry = manifest_assets[path]
            if isinstance(entry, dict) and entry.get("sha256") == digest and entry.get("bytes") == byte_count:
                return path
    return candidates[0]


def _resolve_effective_pdf_bytes(
    pdf_bytes: bytes,
    pagination_meta: dict[str, Any],
    *,
    verify_manifest: bool,
) -> bytes:
    """Resolve raw PDF bytes to the exact paginated coordinate PDF when long-page pagination was used."""
    coord_space = pagination_meta.get("coordinate_space")
    source_sha = pagination_meta.get("source_pdf_sha256")
    derived_sha = pagination_meta.get("derived_pdf_sha256")
    scope = pagination_meta.get("scope")
    options_dict = pagination_meta.get("options")
    source_page_indices = pagination_meta.get("source_page_indices")
    broken_page_indices = pagination_meta.get("broken_page_indices", [])

    if (
        coord_space != "paginated_pdf"
        or not isinstance(source_sha, str)
        or _SHA256_RE.fullmatch(source_sha) is None
        or not isinstance(derived_sha, str)
        or _SHA256_RE.fullmatch(derived_sha) is None
        or scope not in ("document", "selection")
        or not isinstance(options_dict, dict)
        or (
            source_page_indices is not None
            and (not isinstance(source_page_indices, list) or any(type(i) is not int for i in source_page_indices))
        )
        or not isinstance(broken_page_indices, list)
        or any(type(i) is not int for i in broken_page_indices)
    ):
        if verify_manifest:
            raise AssetIntegrityError("Malformed pagination metadata in asset manifest")
        return pdf_bytes

    actual_sha = hashlib.sha256(pdf_bytes).hexdigest()
    if actual_sha == derived_sha.lower():
        return pdf_bytes
    if actual_sha != source_sha.lower():
        if verify_manifest:
            raise AssetIntegrityError("Input PDF does not match paginated manifest source_pdf_sha256 or derived_pdf_sha256")
        return pdf_bytes

    from ..document.image_pagination import ImagePaginationOptions
    from ..document.pdf.pdfium import safe_rewrite_pdf_bytes_with_pdfium_result
    from ..document.pdf_pagination import prepare_long_page_pdf

    try:
        options = ImagePaginationOptions(**options_dict)
    except (TypeError, ValueError) as exc:
        raise AssetIntegrityError(f"Invalid manifest pagination options: {exc}") from exc

    working_bytes = pdf_bytes
    retained = source_page_indices
    broken = broken_page_indices
    if scope == "selection":
        selected = sorted(set(source_page_indices or []) | set(broken_page_indices))
        if not selected:
            raise AssetIntegrityError("Selection pagination manifest has no page indices")
        rewrite = safe_rewrite_pdf_bytes_with_pdfium_result(pdf_bytes, page_indices=selected)
        if rewrite.used_original or rewrite.pdf_bytes is None:
            raise AssetIntegrityError("Unable to extract selected PDF pages for pagination replay")
        working_bytes = rewrite.pdf_bytes
        retained = rewrite.retained_page_indices
        broken = rewrite.broken_page_indices

    prepared = prepare_long_page_pdf(working_bytes, pagination=options)
    if prepared.status != "prepared":
        raise AssetIntegrityError(f"Failed to replay long-page PDF pagination: {prepared.reason}")
    output = prepared.pdf_bytes

    if scope == "selection" and retained is not None and broken:
        from dataclasses import asdict

        from pypdf import PdfReader, PdfWriter

        mappings = [asdict(item) for item in prepared.page_mappings]
        for item in mappings:
            item["source_page_index"] = retained[item["source_page_index"]]
        reader = PdfReader(BytesIO(output))
        writer = PdfWriter()
        by_source: dict[int, list[dict[str, Any]]] = {}
        for item in mappings:
            by_source.setdefault(item["source_page_index"], []).append(item)
        for source_index in sorted(set(retained) | set(broken)):
            if source_index in by_source:
                for item in by_source[source_index]:
                    writer.add_page(reader.pages[item["output_page_index"]])
            else:
                box = reader.pages[0].mediabox
                writer.add_blank_page(width=box.width, height=box.height)
        buffer = BytesIO()
        writer.write(buffer)
        output = buffer.getvalue()

    if verify_manifest and hashlib.sha256(output).hexdigest() != derived_sha.lower():
        raise AssetIntegrityError("Replayed paginated PDF hash disagrees with manifest derived_pdf_sha256")
    return output


def rematerialize_pdf_assets(
    pdf_bytes: bytes,
    middle_json: MiddleJson,
    *,
    verify_manifest: bool = True,
) -> dict[str, bytes]:
    """Regenerate PDF crop images deterministically from ``(pdf_bytes, middle_json)`` without ML models."""
    if middle_json.metadata.file_suffix != "pdf":
        raise ValueError(f"rematerialize_pdf_assets requires a PDF MiddleJson, got {middle_json.metadata.file_suffix!r}")

    manifest_raw = middle_json.extensions.get(ASSET_MANIFEST_EXTENSION)
    manifest_assets: dict[str, Any] = {}
    has_valid_manifest = False
    if manifest_raw is not None:
        if not isinstance(manifest_raw, dict) or manifest_raw.get("version") != 1:
            if verify_manifest:
                raise AssetIntegrityError(f"Missing or unsupported extensions.{ASSET_MANIFEST_EXTENSION}")
        else:
            raw_assets = manifest_raw.get("assets")
            if not isinstance(raw_assets, dict):
                if verify_manifest:
                    raise AssetIntegrityError(f"Malformed extensions.{ASSET_MANIFEST_EXTENSION}.assets")
            else:
                manifest_assets = raw_assets
                has_valid_manifest = True

    layout_ext = middle_json.extensions.get(LAYOUT_EXTENSION)
    default_dpi, default_auto_upscale, default_max_upscale_dpi = _resolve_manifest_render_options(layout_ext)
    rotations_by_page, non_crop_by_page = _layout_page_lookups(layout_ext)

    crop_specs: dict[str, _CropSpec] = {}
    referenced_paths: set[str] = set()
    matched_paths: set[str] = set()
    has_unpathed_payload = False

    for page in middle_json.pages:
        pending = [(block, block) for block in reversed(page.blocks)]
        while pending:
            block, owner = pending.pop()
            if isinstance(block, (CodeBlock, CodeBodyBlock, AlgorithmBodyBlock)):
                continue
            if isinstance(block, (ImageBlock, TableBlock, ChartBlock)):
                owner = block
            if isinstance(block, ImagePayloadBlock):
                safe_path: str | None = None
                parsed_ext: str | None = None
                if block.image_path:
                    safe_path = validate_image_sidecar_path(block.image_path)
                    parsed_ext = PurePosixPath(safe_path).suffix.lstrip(".").lower()
                elif block.image_base64 is not None:
                    has_unpathed_payload = True
                    payload, ext = parse_image_data_uri_strict(block.image_base64)
                    parsed_ext = ext.lower()
                    if owner.index is not None:
                        stem = f"images/page_{page.page_idx}_{owner.type}_{owner.index}"
                        if manifest_assets:
                            digest = hashlib.sha256(payload).hexdigest()
                            safe_path = _match_manifest_path_for_stem(
                                manifest_assets,
                                matched_paths,
                                stem,
                                ext=parsed_ext,
                                digest=digest,
                                byte_count=len(payload),
                            )
                            if safe_path is None and verify_manifest:
                                raise AssetIntegrityError(f"Asset missing from manifest: {stem}.{parsed_ext}")
                        elif verify_manifest and has_valid_manifest:
                            raise AssetIntegrityError(f"Asset missing from manifest: {stem}.{parsed_ext}")
                        elif not verify_manifest:
                            safe_path = f"{stem}.{parsed_ext}"
                    elif verify_manifest and has_valid_manifest:
                        raise AssetIntegrityError(
                            f"Asset missing from manifest for unindexed {owner.type} on page {page.page_idx}"
                        )
                elif manifest_assets and owner.index is not None:
                    stem = f"images/page_{page.page_idx}_{owner.type}_{owner.index}"
                    safe_path = _match_manifest_path_for_stem(manifest_assets, matched_paths, stem)
                    if safe_path is not None:
                        parsed_ext = PurePosixPath(safe_path).suffix.lstrip(".").lower()

                if safe_path is not None:
                    matched_paths.add(safe_path)
                    referenced_paths.add(safe_path)
                    non_crop_set = non_crop_by_page.get(page.page_idx, set())
                    is_non_crop = (block.index is not None and str(block.index) in non_crop_set) or (
                        owner.index is not None and str(owner.index) in non_crop_set
                    )
                    crop_bbox = block.bbox if block.bbox is not None else owner.bbox
                    expected_crop = parsed_ext in {"jpg", "jpeg"} and crop_bbox is not None and not is_non_crop

                    if safe_path in manifest_assets:
                        kind, spec = _parse_manifest_entry(safe_path, manifest_assets[safe_path])
                        if verify_manifest:
                            if expected_crop and kind != "pdf_crop":
                                raise AssetIntegrityError(
                                    f"Manifest entry for PDF crop asset {safe_path} must declare kind='pdf_crop'"
                                )
                            if spec is not None and spec.page_idx != page.page_idx:
                                raise AssetIntegrityError(
                                    f"Manifest page_idx mismatch for {safe_path}: expected {page.page_idx}, got {spec.page_idx}"
                                )
                        if spec is not None and safe_path not in crop_specs:
                            crop_specs[safe_path] = spec
                    elif verify_manifest:
                        if has_valid_manifest:
                            raise AssetIntegrityError(f"Asset missing from manifest: {safe_path}")
                    elif expected_crop and safe_path not in crop_specs:
                        assert crop_bbox is not None
                        rot_map = rotations_by_page.get(page.page_idx, {})
                        raw_angle = rot_map.get(str(block.index), rot_map.get(str(owner.index), 0))
                        crop_specs[safe_path] = _CropSpec(
                            path=safe_path,
                            page_idx=page.page_idx,
                            bbox=crop_bbox,
                            angle=_normalize_quarter_turn_angle(raw_angle),
                            dpi=default_dpi,
                            auto_upscale=default_auto_upscale,
                            max_upscale_dpi=default_max_upscale_dpi,
                        )
            pending.extend((child, owner) for child in reversed(list(iter_child_blocks(block))))

    if verify_manifest and not has_valid_manifest:
        if referenced_paths or has_unpathed_payload:
            raise AssetIntegrityError(f"Missing or unsupported extensions.{ASSET_MANIFEST_EXTENSION}")
        return {}

    expected_crop_paths: set[str] = set()
    if verify_manifest:
        for path, entry in manifest_assets.items():
            kind, _ = _parse_manifest_entry(path, entry)
            if kind == "pdf_crop":
                if path not in referenced_paths:
                    raise AssetIntegrityError(f"Manifest crop asset is not referenced in MiddleJson pages: {path}")
                expected_crop_paths.add(path)

    if not crop_specs:
        if verify_manifest and expected_crop_paths:
            raise AssetIntegrityError(f"Manifest crop completeness mismatch: missing {sorted(expected_crop_paths)}")
        return {}

    pagination_meta = _resolve_manifest_pagination(manifest_raw)
    if pagination_meta is None and not verify_manifest:
        pagination_meta = _resolve_manifest_pagination(layout_ext)
    effective_pdf_bytes = (
        _resolve_effective_pdf_bytes(pdf_bytes, pagination_meta, verify_manifest=verify_manifest)
        if pagination_meta is not None
        else pdf_bytes
    )

    import numpy as np
    import pypdfium2 as pdfium

    from ..assets import image_size as normalize_page_size
    from ..document.pdf.pdfium import close_pdfium_child, close_pdfium_document, pdfium_guard
    from ..document.pdf.raster import page_to_image
    from ..document.pdf.visuals import _bbox_to_pixel_bbox
    from ..foundation._image_operations import crop_rgb_as_jpeg_bytes

    by_render_key: dict[tuple[int, int, bool, int], list[_CropSpec]] = {}
    for spec in crop_specs.values():
        key = (spec.page_idx, spec.dpi, spec.auto_upscale, spec.max_upscale_dpi)
        by_render_key.setdefault(key, []).append(spec)

    regenerated: dict[str, bytes] = {}
    pdf_doc = None
    with pdfium_guard():
        try:
            pdf_doc = pdfium.PdfDocument(effective_pdf_bytes)
            page_count = len(pdf_doc)
            for (page_idx, dpi, auto_upscale, max_upscale_dpi), specs in sorted(by_render_key.items()):
                if not 0 <= page_idx < page_count:
                    raise AssetIntegrityError(f"Manifest page_idx={page_idx} out of bounds for PDF with {page_count} page(s)")
                page = None
                pil_img = None
                rgb_img = None
                try:
                    page = pdf_doc[page_idx]
                    pil_img, _ = page_to_image(
                        page,
                        dpi=dpi,
                        auto_upscale=auto_upscale,
                        max_upscale_dpi=max_upscale_dpi,
                    )
                    if getattr(pil_img, "mode", None) == "RGB":
                        page_rgb = pil_img
                    else:
                        rgb_img = pil_img.convert("RGB")
                        page_rgb = rgb_img
                    page_size = normalize_page_size(page_rgb)
                    np_image = np.asarray(page_rgb)
                    for spec in specs:
                        pixel_bbox = _bbox_to_pixel_bbox(spec.bbox, page_size)
                        if pixel_bbox is None:
                            raise AssetIntegrityError(f"Invalid crop bbox for {spec.path}: {spec.bbox}")
                        payload = crop_rgb_as_jpeg_bytes(np_image, pixel_bbox, spec.angle)
                        if not payload:
                            raise AssetIntegrityError(f"Empty crop or JPEG failure for {spec.path}")
                        if verify_manifest:
                            entry = manifest_assets[spec.path]
                            actual_sha = hashlib.sha256(payload).hexdigest()
                            if len(payload) != entry["bytes"] or actual_sha != entry["sha256"].lower():
                                raise AssetIntegrityError(
                                    f"Asset integrity check failed for {spec.path}: "
                                    f"expected ({entry['bytes']} bytes, {entry['sha256']}), "
                                    f"got ({len(payload)} bytes, {actual_sha})"
                                )
                        regenerated[spec.path] = payload
                finally:
                    if rgb_img is not None:
                        rgb_img.close()
                    if pil_img is not None:
                        pil_img.close()
                    close_pdfium_child(page)
        finally:
            close_pdfium_document(pdf_doc)

    if verify_manifest and set(regenerated) != expected_crop_paths:
        missing = sorted(expected_crop_paths - set(regenerated))
        extra = sorted(set(regenerated) - expected_crop_paths)
        raise AssetIntegrityError(f"Manifest crop completeness mismatch: missing={missing}, extra={extra}")

    return dict(sorted(regenerated.items()))


__all__ = ["AssetIntegrityError", "rematerialize_pdf_assets"]
