"""Unit tests for docvortex_asset_manifest emission and deterministic rematerialize_pdf_assets."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from docvortex import analyze, postprocess_document
from docvortex.export import AssetIntegrityError, attach_pdf_asset_manifest, materialize_middle, rematerialize_pdf_assets
from docvortex.schema import MiddleJson


def _pdf_with_embedded_raster() -> bytes:
    raster = Image.new("RGB", (240, 160), (40, 120, 200))
    for x in range(40, 200, 20):
        raster.paste((220, 180, 40), (x, 20, x + 10, 140))
    buf = BytesIO()
    canvas = Canvas(buf, pagesize=(595, 842))
    canvas.setFont("Helvetica", 11)
    for idx in range(6):
        canvas.drawString(72, 780 - idx * 16, f"Line {idx + 1}: Native PDF text paragraph before embedded diagram.")
    canvas.drawInlineImage(raster, 72, 420, width=240, height=160)
    canvas.showPage()
    canvas.setFont("Helvetica", 11)
    for idx in range(6):
        canvas.drawString(72, 780 - idx * 16, f"Page 2 line {idx + 1}: Continuation prose without any raster figures.")
    canvas.showPage()
    canvas.save()
    return buf.getvalue()


def test_rematerialize_pdf_assets_achieves_byte_for_byte_sha256_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_bytes = _pdf_with_embedded_raster()
    monkeypatch.setenv("DOCVORTEX_PDF_RENDER_DPI", "150")
    monkeypatch.setenv("DOCVORTEX_PDF_AUTO_UPSCALE", "0")
    monkeypatch.setenv("DOCVORTEX_PDF_MAX_UPSCALE_DPI", "220")
    analyzed = analyze(pdf_bytes, file_suffix="pdf", parse_mode="txt", pdf_structure="off")
    doc_result = postprocess_document(analyzed.model_json)
    exported, assets = materialize_middle(doc_result.middle_json, doc_result.assets)
    assert dict(assets) == dict(doc_result.assets)
    # Materializing an already-materialized MiddleJson without AssetStore must preserve the manifest.
    re_exported, re_assets = materialize_middle(doc_result.middle_json)
    assert re_assets == {}
    assert re_exported == doc_result.middle_json
    assert assets, "Expected raster image asset to be extracted"

    manifest = exported.extensions["docvortex_asset_manifest"]
    assert manifest["version"] == 1
    assert set(manifest["assets"]) == set(assets)
    for path, payload in assets.items():
        entry = manifest["assets"][path]
        assert entry["kind"] == "pdf_crop"
        assert entry["sha256"] == sha256(payload).hexdigest()
        assert entry["bytes"] == len(payload)
        assert entry["dpi"] == 150
        assert entry["auto_upscale"] is False
        assert entry["max_upscale_dpi"] == 220

    # Reset process env back to defaults: rematerialize must use manifest-recorded params cleanly.
    monkeypatch.delenv("DOCVORTEX_PDF_RENDER_DPI")
    monkeypatch.delenv("DOCVORTEX_PDF_AUTO_UPSCALE")
    monkeypatch.delenv("DOCVORTEX_PDF_MAX_UPSCALE_DPI")

    rematerialized = rematerialize_pdf_assets(pdf_bytes, exported, verify_manifest=True)
    assert dict(assets) == rematerialized
    for path, payload in rematerialized.items():
        assert sha256(payload).hexdigest() == sha256(assets[path]).hexdigest()


def test_rematerialize_fail_closed_and_non_verify_fallback() -> None:
    pdf_bytes = _pdf_with_embedded_raster()
    doc_result = postprocess_document(analyze(pdf_bytes, file_suffix="pdf", parse_mode="txt", pdf_structure="off").model_json)
    exported, assets = doc_result.middle_json, doc_result.assets

    tampered_sha = exported.model_copy(deep=True)
    first_path = next(iter(assets))
    tampered_sha.extensions["docvortex_asset_manifest"]["assets"][first_path]["sha256"] = "0" * 64
    with pytest.raises(AssetIntegrityError, match="integrity check failed"):
        rematerialize_pdf_assets(pdf_bytes, tampered_sha, verify_manifest=True)

    mismatched_page = exported.model_copy(deep=True)
    mismatched_page.extensions["docvortex_asset_manifest"]["assets"][first_path]["page_idx"] = 99
    with pytest.raises(AssetIntegrityError, match="page_idx mismatch"):
        rematerialize_pdf_assets(pdf_bytes, mismatched_page, verify_manifest=True)

    out_of_range = exported.model_copy(deep=True)
    out_of_range.pages[0].page_idx = 99
    out_of_range.extensions["docvortex_asset_manifest"]["assets"][first_path]["page_idx"] = 99
    with pytest.raises(AssetIntegrityError, match="out of bounds"):
        rematerialize_pdf_assets(pdf_bytes, out_of_range, verify_manifest=True)

    missing_manifest = exported.model_copy(deep=True)
    del missing_manifest.extensions["docvortex_asset_manifest"]
    with pytest.raises(AssetIntegrityError, match="docvortex_asset_manifest"):
        rematerialize_pdf_assets(pdf_bytes, missing_manifest, verify_manifest=True)

    assert rematerialize_pdf_assets(pdf_bytes, missing_manifest, verify_manifest=False) == dict(assets)

    unreferenced_manifest = exported.model_copy(deep=True)
    unreferenced_manifest.extensions["docvortex_asset_manifest"]["assets"]["images/ghost.jpg"] = {
        "kind": "pdf_crop",
        "sha256": "a" * 64,
        "bytes": 12,
        "page_idx": 0,
        "block_type": "image",
        "bbox": [0.1, 0.1, 0.5, 0.5],
        "angle": 0,
        "dpi": 200,
        "auto_upscale": True,
        "max_upscale_dpi": 320,
    }
    with pytest.raises(AssetIntegrityError, match="not referenced"):
        rematerialize_pdf_assets(pdf_bytes, unreferenced_manifest, verify_manifest=True)


def test_materialize_middle_marks_native_image_ready_as_hash_only_and_skips_recrop() -> None:
    import base64

    pdf_bytes = _pdf_with_embedded_raster()
    analyzed = analyze(pdf_bytes, file_suffix="pdf", parse_mode="txt", pdf_structure="auto")
    doc_result = postprocess_document(analyzed.model_json)
    exported, assets = doc_result.middle_json, doc_result.assets
    rematerialized = rematerialize_pdf_assets(pdf_bytes, exported, verify_manifest=True)
    assert set(rematerialized).issubset(set(assets))
    for path, payload in rematerialized.items():
        assert payload == assets[path]

    # Explicit hash-only _native_image_ready check
    sample = b"\xff\xd8\xff\xe0"
    uri = "data:image/jpeg;base64," + base64.b64encode(sample).decode("ascii")
    manual = MiddleJson.from_dict(
        {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "is_full_document": False,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "docvortex", "version": "test"}},
            "extensions": {
                "docvortex_layout": {
                    "version": 1,
                    "pages": [{"page_idx": 0, "width_pt": 595, "height_pt": 842, "non_crop_images": ["0"]}],
                }
            },
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "image",
                            "index": 0,
                            "bbox": [0.1, 0.1, 0.5, 0.5],
                            "content": [
                                {
                                    "type": "image_body",
                                    "index": 0,
                                    "bbox": [0.1, 0.1, 0.5, 0.5],
                                    "image_base64": uri,
                                    "content": "",
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    )
    manual_exp, manual_assets = materialize_middle(manual)
    entry = manual_exp.extensions["docvortex_asset_manifest"]["assets"]["images/page_0_image_0.jpg"]
    assert entry == {"kind": "non_crop", "sha256": sha256(sample).hexdigest(), "bytes": len(sample)}
    assert set(manual_assets) == {"images/page_0_image_0.jpg"}
    assert rematerialize_pdf_assets(pdf_bytes, manual_exp, verify_manifest=True) == {}


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rematerialize_rotated_crops_matches_sha256_for_all_angles(angle: int) -> None:
    from docvortex.document.pdf import PDFDocument
    from docvortex.document.pdf.layout import (
        LAYOUT_EXTENSION,
        attach_layout_image_rotations,
        attach_layout_render_options,
        extract_layout_geometry,
    )
    from docvortex.document.pdf.raster import _resolve_render_options
    from docvortex.document.pdf.visuals import attach_visual_block_images_from_pdf
    from docvortex.postprocess.document import model_json_to_middle_json
    from docvortex.schema import ModelJson

    pdf_bytes = _pdf_with_embedded_raster()
    dpi, auto_upscale, max_upscale_dpi = _resolve_render_options(None, None, None)
    pages = [[{"type": "image", "bbox": [0.1, 0.25, 0.6, 0.55], "angle": angle, "content": ""}], []]
    with PDFDocument(pdf_bytes) as doc:
        geometry, _ = extract_layout_geometry(doc, None)
        attach_visual_block_images_from_pdf(doc, pages, dpi=dpi, auto_upscale=auto_upscale, max_upscale_dpi=max_upscale_dpi)
        attach_layout_image_rotations(geometry, pages, None)
        attach_layout_render_options(geometry, dpi=dpi, auto_upscale=auto_upscale, max_upscale_dpi=max_upscale_dpi)

    model = ModelJson(
        pages=pages,
        page_index_map=[],
        metadata={"file_suffix": "pdf", "producer": {"name": "docvortex", "version": "test"}},
        extensions={LAYOUT_EXTENSION: geometry},
    )
    middle = model_json_to_middle_json(model)
    exported, assets = materialize_middle(middle)
    rematerialized = rematerialize_pdf_assets(pdf_bytes, exported, verify_manifest=True)
    assert rematerialized == dict(assets)
    assert exported.extensions["docvortex_asset_manifest"]["assets"]["images/page_0_image_0.jpg"]["angle"] == angle


def test_materialize_middle_skips_manifest_for_non_pdf_documents() -> None:
    html_middle = MiddleJson.from_dict(
        {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "is_full_document": True,
            "metadata": {"file_suffix": "html", "producer": {"name": "docvortex", "version": "test"}},
            "pages": [],
        }
    )
    exported, _ = materialize_middle(html_middle)
    assert "docvortex_asset_manifest" not in exported.extensions


def test_manifest_rejects_deleted_bbox_kind_downgrade_and_supports_in_memory_and_zero_asset_pdfs() -> None:
    from docvortex.document.pdf.layout import merge_layout_extensions
    from docvortex.postprocess.document import model_json_to_middle_json

    raster_a = Image.new("RGB", (180, 120), (20, 90, 180))
    raster_b = Image.new("RGB", (180, 120), (180, 90, 20))
    buf = BytesIO()
    canvas = Canvas(buf, pagesize=(595, 842))
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 780, "First figure caption above embedded image.")
    canvas.drawInlineImage(raster_a, 72, 560, width=180, height=120)
    canvas.drawInlineImage(raster_b, 72, 320, width=180, height=120)
    canvas.showPage()
    canvas.save()
    pdf_bytes = buf.getvalue()

    analyzed = analyze(pdf_bytes, file_suffix="pdf", parse_mode="txt", pdf_structure="off")
    in_mem_middle = model_json_to_middle_json(analyzed.model_json)
    attach_pdf_asset_manifest(in_mem_middle)
    assert "docvortex_asset_manifest" in in_mem_middle.extensions

    doc_result = postprocess_document(analyzed.model_json)
    exported, assets = doc_result.middle_json, doc_result.assets
    assert len(assets) == 2
    assert rematerialize_pdf_assets(pdf_bytes, in_mem_middle, verify_manifest=True) == dict(assets)

    emptied_in_mem = in_mem_middle.model_copy(deep=True)
    emptied_in_mem.extensions["docvortex_asset_manifest"]["assets"] = {}
    with pytest.raises(AssetIntegrityError, match="Asset missing from manifest"):
        rematerialize_pdf_assets(pdf_bytes, emptied_in_mem, verify_manifest=True)

    first_path, second_path = sorted(assets)

    missing_bbox = exported.model_copy(deep=True)
    del missing_bbox.extensions["docvortex_asset_manifest"]["assets"][first_path]["bbox"]
    with pytest.raises(AssetIntegrityError, match="Malformed pdf_crop"):
        rematerialize_pdf_assets(pdf_bytes, missing_bbox, verify_manifest=True)

    missing_kind = exported.model_copy(deep=True)
    del missing_kind.extensions["docvortex_asset_manifest"]["assets"][first_path]["kind"]
    with pytest.raises(AssetIntegrityError, match="kind"):
        rematerialize_pdf_assets(pdf_bytes, missing_kind, verify_manifest=True)

    downgraded = exported.model_copy(deep=True)
    downgraded.extensions["docvortex_asset_manifest"]["assets"][first_path] = {
        "kind": "non_crop",
        "sha256": exported.extensions["docvortex_asset_manifest"]["assets"][first_path]["sha256"],
        "bytes": exported.extensions["docvortex_asset_manifest"]["assets"][first_path]["bytes"],
    }
    with pytest.raises(AssetIntegrityError, match="must declare kind='pdf_crop'"):
        rematerialize_pdf_assets(pdf_bytes, downgraded, verify_manifest=True)

    text_only_middle = MiddleJson.from_dict(
        {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "is_full_document": True,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "docvortex", "version": "test"}},
            "pages": [{"page_idx": 0, "blocks": []}],
        }
    )
    zero_exp, zero_assets = materialize_middle(text_only_middle)
    assert zero_assets == {}
    assert "docvortex_asset_manifest" not in zero_exp.extensions
    assert rematerialize_pdf_assets(pdf_bytes, zero_exp, verify_manifest=True) == {}

    batch_a = {
        "docvortex_layout": {"version": 1, "pages": [{"page_idx": 0, "width_pt": 595, "height_pt": 842}]},
        "docvortex_asset_manifest": {
            "version": 1,
            "assets": {first_path: exported.extensions["docvortex_asset_manifest"]["assets"][first_path]},
        },
    }
    batch_b = {
        "docvortex_layout": {"version": 1, "pages": [{"page_idx": 1, "width_pt": 595, "height_pt": 842}]},
        "docvortex_asset_manifest": {
            "version": 1,
            "assets": {
                second_path: {**exported.extensions["docvortex_asset_manifest"]["assets"][second_path], "page_idx": 1},
            },
        },
    }
    merged = merge_layout_extensions(batch_a, batch_b, [1])
    assert set(merged["docvortex_asset_manifest"]["assets"]) == {first_path, second_path}
