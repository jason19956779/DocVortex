"""Unit tests for Wave 2 DocVortex classification and attested-compound hyphenation fixes."""

from __future__ import annotations

from importlib import import_module

import pytest

from docvortex.content.inline import join_inline_spans
from docvortex.content.text import (
    collect_attested_hyphen_compounds,
    merge_text_line_contents,
    resolve_text_line_boundary,
)
from docvortex.document.pdf import PDFDocument
from docvortex.schema import TextSpan

classify = import_module("docvortex.document.pdf.classify")


def _build_pdf(objects: list[bytes]) -> bytes:
    """Write a minimal valid PDF with xref table (object 1 is catalog)."""
    out, offsets = bytearray(b"%PDF-1.7\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def _ligature_pdf(*, to_unicode_body: bytes, use_lig_font: bool) -> bytes:
    """Build a 1-page PDF with a Type1 font defining /Differences [30 /f_i /T_h]."""
    cmap = (
        b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        b"1 begincodespacerange\n<00><ff>\nendcodespacerange\n"
        + to_unicode_body
        + b"\nendcmap\nend end\n"
    )
    if use_lig_font:
        stream = b"BT /FL 11 Tf 72 720 Td (" + b"Hello world sample text line " * 4 + b") Tj ET\n"
    else:
        stream = b"BT /F1 11 Tf 72 720 Td (" + b"Hello world sample text line " * 4 + b") Tj ET\n"
    return _build_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 4 0 R /Contents 5 0 R >>",
            b"<< /Font << /F1 6 0 R /FL 7 0 R >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            (
                b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+LigTest "
                b"/Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding "
                b"/Differences [30 /f_i /T_h] >> /ToUnicode 8 0 R >>"
            ),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
        ]
    )


def test_truncated_ligature_to_unicode_routes_active_broken_font_to_ocr() -> None:
    truncated_cmap = b"2 beginbfrange\n<1e><1e><0069>\n<1f><1f><0068>\nendbfrange"
    valid_cmap = b"2 beginbfchar\n<1e><00660069>\n<1f><00540068>\nendbfchar"

    active_broken = _ligature_pdf(to_unicode_body=truncated_cmap, use_lig_font=True)
    active_valid = _ligature_pdf(to_unicode_body=valid_cmap, use_lig_font=True)
    unused_broken = _ligature_pdf(to_unicode_body=truncated_cmap, use_lig_font=False)

    with PDFDocument(active_broken) as doc:
        assert doc.classify() == "ocr"
    with PDFDocument(active_valid) as doc:
        assert doc.classify() == "txt"
    with PDFDocument(unused_broken) as doc:
        assert doc.classify() == "txt"


def test_truncated_ligature_usage_signal_respects_thresholds() -> None:
    font_signal = {"triggered": True, "page_fonts": {0: {"MinionPro-Regular"}}}
    low_usage = [
        {
            "page_index": 0,
            "non_generated_char_count": 500,
            "font_non_generated_char_counts": {"MinionPro-Regular": 10},
        }
    ]
    high_usage = [
        {
            "page_index": 0,
            "non_generated_char_count": 500,
            "font_non_generated_char_counts": {"MinionPro-Regular": 120},
        }
    ]
    assert classify._get_truncated_ligature_usage_signal_from_samples(low_usage, font_signal, 30, 0.01)["triggered"] is False
    assert classify._get_truncated_ligature_usage_signal_from_samples(high_usage, font_signal, 30, 0.01)["triggered"] is True


def test_attested_hyphen_compounds_preserve_hard_hyphens_and_join_normal_wraps() -> None:
    sample_texts = [
        "We compare objective-list theories with hedonism.",
        "This paper evaluates mixed-methods research designs.",
    ]
    attested = collect_attested_hyphen_compounds(sample_texts)
    assert ("objective", "list") in attested
    assert ("mixed", "methods") in attested
    assert ("mixed", "method") in attested

    assert (
        merge_text_line_contents(["the objective-", "list theory"], attested_compounds=attested) == "the objective-list theory"
    )
    assert (
        merge_text_line_contents(["using mixed-", "method designs"], attested_compounds=attested)
        == "using mixed-method designs"
    )
    # Non-attested ordinary word wrap must still de-hyphenate.
    assert (
        merge_text_line_contents(["modern govern-", "ment policy"], attested_compounds=attested) == "modern government policy"
    )
    # Default behavior without attested compounds remains unchanged.
    assert resolve_text_line_boundary("the objective-", next_content="list theory") == ("the objective", "")

    # Optional parameter works cleanly on inline span joining too.
    joined = join_inline_spans(
        [[TextSpan(type="text", content="the objective-")], [TextSpan(type="text", content="list theory")]],
        attested_compounds=attested,
    )
    assert "".join(span.content for span in joined if isinstance(span, TextSpan)) == "the objective-list theory"


def test_unicode_fallback_recovers_unambiguous_underscore_ligatures(monkeypatch: pytest.MonkeyPatch) -> None:
    unicode_fallback = import_module("docvortex.document.pdf.unicode_fallback")
    monkeypatch.setattr(unicode_fallback, "_type1_glyph_names", lambda _desc: {"f_l", "f_f", "foo_bar"})

    symbolic_font = {"/Subtype": "/Type1", "/FontDescriptor": {"/Flags": 4}}
    nonsymbolic_font = {"/Subtype": "/Type1", "/FontDescriptor": {"/Flags": 33}}
    names = {63: "f_l", 21: "f_f", 90: "foo_bar"}

    assert unicode_fallback._embedded_glyph_names(symbolic_font, names) == {
        63: (63, ord("\ufb02")),
        21: (21, ord("\ufb00")),
    }
    # Non-symbolic Type1 fonts recover explicit unambiguous underscore ligatures without loosening single-char AGL.
    assert unicode_fallback._embedded_glyph_names(nonsymbolic_font, names) == {
        63: (63, ord("\ufb02")),
        21: (21, ord("\ufb00")),
    }
