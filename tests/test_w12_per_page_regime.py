"""Unit tests for Wave 12 per-page PDF regime classification and refinement OCR guards."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

from docvortex.document.pdf import classify as classify_mod
from docvortex.postprocess.hybrid import refinement as refinement_mod


class _FakePdfDoc:
    def __init__(self, sizes: list[tuple[float, float]]) -> None:
        self._sizes = sizes

    def __len__(self) -> int:
        return len(self._sizes)

    def get_page_size(self, index: int) -> tuple[float, float]:
        return self._sizes[index]


def _sample(
    page_index: int,
    *,
    cleaned_len: int = 1000,
    char_count: int = 1000,
    image_coverage: float = 0.0,
    image_backed_ocr: bool = False,
    unicode_errors: int = 0,
) -> dict[str, Any]:
    return {
        "page_index": page_index,
        "text": "a" * char_count,
        "cleaned_text": "a" * cleaned_len,
        "char_count": char_count,
        "null_char_count": 0,
        "replacement_char_count": 0,
        "control_char_count": 0,
        "private_use_char_count": 0,
        "unicode_map_error_count": unicode_errors,
        "font_name_counts": {},
        "non_generated_char_count": char_count,
        "font_non_generated_char_counts": {},
        "font_non_generated_cjk_char_counts": {},
        "image_coverage_ratio": image_coverage,
        "image_backed_ocr": image_backed_ocr,
        "image_text_chars": 0,
        "painted_image_text_chars": 0,
        "pixel_probe_performed": False,
    }


def test_classify_pages_txt_doc_routes_scanned_and_severe_error_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _FakePdfDoc([(612.0, 792.0)] * 5)
    samples = [
        # 0: scanned cover image
        _sample(0, cleaned_len=0, char_count=0, image_coverage=1.0),
        # 1: low-char native title page (Ravitch counterexample -> stays txt)
        _sample(1, cleaned_len=13, char_count=17, image_coverage=0.0),
        # 2: localized image_backed_ocr -> ocr
        _sample(2, cleaned_len=800, char_count=900, image_coverage=0.95, image_backed_ocr=True),
        # 3: severe unicode map error >= 15% -> ocr
        _sample(3, cleaned_len=500, char_count=500, unicode_errors=100),
        # 4: clean native body -> txt
        _sample(4, cleaned_len=2000, char_count=2200, image_coverage=0.0),
    ]
    monkeypatch.setattr(classify_mod, "pdfium_guard", nullcontext)
    monkeypatch.setattr(classify_mod, "_collect_pdfium_text_samples", lambda _d, _i: samples)
    monkeypatch.setattr(
        classify_mod,
        "_get_font_resource_signals_pypdf",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pypdf must not run for txt fast path")),
    )
    modes = classify_mod.classify_pages(doc, b"%PDF", document_mode="txt")
    assert modes == ["ocr", "txt", "ocr", "ocr", "txt"]


def test_classify_pages_ocr_doc_fast_path_and_clean_page_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(classify_mod, "pdfium_guard", nullcontext)

    # Pure OCR doc skips pypdf scan completely.
    pure_doc = _FakePdfDoc([(612.0, 792.0)] * 2)
    pure_samples = [
        _sample(0, image_coverage=1.0, image_backed_ocr=True),
        _sample(1, cleaned_len=0, char_count=0, image_coverage=1.0),
    ]
    monkeypatch.setattr(classify_mod, "_collect_pdfium_text_samples", lambda _d, _i: pure_samples)
    monkeypatch.setattr(
        classify_mod,
        "_get_font_resource_signals_pypdf",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pypdf must not run when no clean candidates exist")),
    )
    assert classify_mod.classify_pages(pure_doc, b"%PDF", document_mode="ocr") == ["ocr", "ocr"]

    # Mixed OCR doc promotes a clean native page to txt when no font/quality signals fire.
    mixed_doc = _FakePdfDoc([(612.0, 792.0)] * 2)
    mixed_samples = [
        _sample(0, image_coverage=1.0, image_backed_ocr=True),
        _sample(1, cleaned_len=1200, char_count=1200, image_coverage=0.0),
    ]
    called_indices: list[list[int]] = []

    def _fake_font_signals(_bytes: bytes, page_indices: list[int]) -> dict[str, Any]:
        called_indices.append(page_indices)
        return {
            "cid_without_to_unicode_usage": {},
            "latin_charset_with_to_unicode": {"triggered": False, "page_fonts": {}},
            "truncated_ligature_to_unicode": {"triggered": False, "page_fonts": {}},
        }

    monkeypatch.setattr(classify_mod, "_collect_pdfium_text_samples", lambda _d, _i: mixed_samples)
    monkeypatch.setattr(classify_mod, "_get_font_resource_signals_pypdf", _fake_font_signals)
    assert classify_mod.classify_pages(mixed_doc, b"%PDF", document_mode="ocr") == ["ocr", "txt"]
    assert called_indices == [[1]]


def test_apply_hybrid_refinements_skips_ocr_pages_in_pdf_backed_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[int]] = {}

    def _record(name: str) -> Any:
        def _fn(pages: list[dict[str, Any]], *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            seen[name] = [p["page_idx"] for p in pages]
            return []

        return _fn

    for pass_name, fn_name in (
        ("geometry_repairs", "repair_hybrid_geometry"),
        ("table_decimal_repair", "repair_table_decimals"),
        ("table_quote_sync", "sync_table_apostrophes"),
        ("false_bold_cleanup", "strip_false_bold_regular_fonts"),
        ("operator_formatting", "project_operator_macros"),
        ("assignment_recovery", "recover_dual_index_assignments"),
        ("decimal_repair", "recover_split_decimal_units"),
        ("tab_whitespace_cleanup", "clean_prose_tabs"),
    ):
        monkeypatch.setattr(refinement_mod, fn_name, _record(pass_name))

    doc = {
        "pages": [{"page_idx": 0, "blocks": []}, {"page_idx": 1, "blocks": []}],
        "extensions": {"mineru": {"parse_mode": "txt"}},
    }
    refinement_mod.apply_hybrid_refinements(doc, pdf_document=object(), ocr_page_indices={0})

    for pdf_pass in (
        "geometry_repairs",
        "table_decimal_repair",
        "table_quote_sync",
        "false_bold_cleanup",
        "operator_formatting",
        "assignment_recovery",
        "decimal_repair",
    ):
        assert seen[pdf_pass] == [1], pdf_pass
    assert seen["tab_whitespace_cleanup"] == [0, 1]
