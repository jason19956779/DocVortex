"""Unit tests for Wave 9A refinement OCR guard/kill-switches and Stage 1B fuzzy header bands."""

from __future__ import annotations

from typing import Any

import pytest

from docvortex.postprocess.hybrid import refinement, stage1b


def test_apply_hybrid_refinements_suppresses_pdf_in_ocr_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_pdfs: list[Any] = []

    def _spy(pages: Any, pdf_doc: Any, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen_pdfs.append(pdf_doc)
        return []

    monkeypatch.setattr(refinement, "repair_table_decimals", _spy)
    monkeypatch.setattr(refinement, "sync_table_apostrophes", _spy)
    monkeypatch.setattr(refinement, "strip_false_bold_regular_fonts", _spy)
    monkeypatch.setattr(refinement, "project_operator_macros", _spy)
    monkeypatch.setattr(refinement, "recover_dual_index_assignments", _spy)
    monkeypatch.setattr(refinement, "recover_split_decimal_units", _spy)
    sentinel_pdf = object()

    # Explicit parse_mode="ocr" suppresses pdf_document for all PDF-backed passes.
    refinement.apply_hybrid_refinements({"pages": []}, pdf_document=sentinel_pdf, parse_mode="ocr")
    assert seen_pdfs and all(p is None for p in seen_pdfs)

    # Inferred from extensions.mineru.parse_mode == "ocr" also suppresses pdf_document.
    seen_pdfs.clear()
    refinement.apply_hybrid_refinements(
        {"pages": [], "extensions": {"mineru": {"parse_mode": "ocr"}}},
        pdf_document=sentinel_pdf,
    )
    assert seen_pdfs and all(p is None for p in seen_pdfs)

    # In txt mode, pdf_document passes through normally.
    seen_pdfs.clear()
    refinement.apply_hybrid_refinements({"pages": []}, pdf_document=sentinel_pdf, parse_mode="txt")
    assert seen_pdfs and all(p is sentinel_pdf for p in seen_pdfs)


def test_apply_hybrid_refinements_skip_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCVORTEX_HYBRID_REFINE_SKIP", "tab_whitespace_cleanup, statistical_formatting")
    doc = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "text",
                        "index": 0,
                        "bbox": [0.1, 0.2, 0.9, 0.3],
                        "content": [{"type": "text", "content": "foo\tbar", "styles": []}],
                    }
                ],
            }
        ]
    }
    res = refinement.apply_hybrid_refinements(doc)
    assert res["counts"]["tab_whitespace_cleanup"] == 0
    assert res["counts"]["statistical_formatting"] == 0
    assert doc["pages"][0]["blocks"][0]["content"][0]["content"] == "foo\tbar"


def test_stage1b_fuzzy_bands_cluster_ocr_typo_headers_and_exclude_numbered_labels() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.10, 0.04, 0.45, 0.06],
                    "content": [{"type": "text", "content": "Discovering Causal Structure", "styles": []}],
                    "lines": [{"bbox": [0.10, 0.04, 0.45, 0.06]}],
                },
                {
                    "type": "text",
                    "index": 1,
                    "bbox": [0.10, 0.08, 0.60, 0.10],
                    "content": [{"type": "text", "content": "Table 1 alpha beta gamma delta", "styles": []}],
                    "lines": [{"bbox": [0.10, 0.08, 0.60, 0.10]}],
                },
            ],
        },
        {
            "page_idx": 1,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.10, 0.042, 0.45, 0.062],
                    "content": [{"type": "text", "content": "Discovering Causa1 Structure", "styles": []}],
                    "lines": [{"bbox": [0.10, 0.042, 0.45, 0.062]}],
                },
                {
                    "type": "text",
                    "index": 1,
                    "bbox": [0.10, 0.08, 0.60, 0.10],
                    "content": [{"type": "text", "content": "Table 2 alpha beta gamna delta", "styles": []}],
                    "lines": [{"bbox": [0.10, 0.08, 0.60, 0.10]}],
                },
            ],
        },
    ]
    report = stage1b.apply_stage1b_roles(pages, body_pitch=None)
    assert pages[0]["blocks"][0]["type"] == "header"
    assert pages[1]["blocks"][0]["type"] == "header"
    assert pages[0]["blocks"][1]["type"] == "text"
    assert pages[1]["blocks"][1]["type"] == "text"
    reasons = {r["id"]: r["reason"] for r in report["reclassified"]}
    assert reasons["0/0"] == "repeating_band_exact"
    assert reasons["1/0"] == "repeating_band_fuzzy"
