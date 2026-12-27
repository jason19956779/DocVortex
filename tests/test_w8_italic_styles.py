"""Unit tests for Wave 8 opt-in native PDF italic style detection."""

from __future__ import annotations

import pytest

from docvortex.analyzers.native.pdf.inline.detection import detect_pdf_text_style_lines
from docvortex.analyzers.native.pdf.inline.matching import _filter_line_styles_for_block
from docvortex.analyzers.native.pdf.inline.owned_styles import detect_owned_style_lines
from docvortex.analyzers.native.pdf.inline.types import PDFTextStyleLine, PDFTextStyleRange
from docvortex.analyzers.native.pdf.models import _LineItem
from docvortex.schema import RAW_CAPTION, BlockType


def _make_chars(text: str, font_name: str, *, flags: int = 0, weight: float = 400.0, start_idx: int = 0) -> list[dict]:
    chars: list[dict] = []
    for offset, ch in enumerate(text):
        x0 = 10.0 + (start_idx + offset) * 6.0
        chars.append(
            {
                "char": ch,
                "char_idx": start_idx + offset,
                "bbox": (x0, 10.0, x0 + 5.5, 22.0),
                "font": {"name": font_name, "flags": flags, "weight": weight},
            }
        )
    return chars


def _make_line(chars: list[dict], source_index: int = 0) -> _LineItem:
    return _LineItem(
        text="".join(c["char"] for c in chars),
        bbox=(chars[0]["bbox"][0], 10.0, chars[-1]["bbox"][2], 22.0),
        angle=0,
        source_index=source_index,
        chars=chars,
    )


def _detected_text_styles(chars: list[dict]) -> list[tuple[str, tuple[str, ...]]]:
    lines = detect_pdf_text_style_lines([_make_line(chars)], [])
    assert len(lines) <= 1
    if not lines:
        return []
    line = lines[0]
    return [(line.text[r.start : r.end], r.styles) for r in line.style_ranges]


def test_italic_enabled_by_default_and_kill_switch_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCVORTEX_PDF_ITALIC_STYLES", raising=False)
    chars = _make_chars("hello", "Times-Italic", flags=64)
    assert _detected_text_styles(chars) == [("hello", ("italic",))]
    sample = [PDFTextStyleLine((0.0, 0.0, 10.0, 10.0), "hello", (PDFTextStyleRange(0, 5, ("italic",)),), 0)]
    assert _filter_line_styles_for_block(sample, BlockType.TEXT)[0].style_ranges == (PDFTextStyleRange(0, 5, ("italic",)),)

    monkeypatch.setenv("DOCVORTEX_PDF_ITALIC_STYLES", "0")
    assert _detected_text_styles(chars) == []
    assert _filter_line_styles_for_block(sample, BlockType.TEXT)[0].style_ranges == ()


def test_italic_enabled_font_names_and_bold_italic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCVORTEX_PDF_ITALIC_STYLES", "1")
    for font_name, flags, expected in [
        ("Times-Italic", 64, ("italic",)),
        ("Times-BoldItalic", 0, ("bold", "italic")),
        ("AdvPTimesI", 0, ("italic",)),
        ("LinLibertineTI", 64, ("italic",)),
        ("Helvetica-Oblique", 0, ("italic",)),
    ]:
        chars = _make_chars("emphasis", font_name, flags=flags)
        assert _detected_text_styles(chars) == [("emphasis", expected)], font_name


def test_italic_enabled_excludes_math_fonts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCVORTEX_PDF_ITALIC_STYLES", "1")
    for math_font in ("LibertineMathMI", "RMTMI", "XCharterMathMI", "CMMI10", "CMSY8"):
        chars = _make_chars("alpha", math_font, flags=64)
        assert _detected_text_styles(chars) == [], math_font


def test_italic_enabled_drops_single_char_and_punct_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCVORTEX_PDF_ITALIC_STYLES", "1")
    mixed = (
        _make_chars("abc", "Times-Roman", start_idx=0)
        + _make_chars("p", "Times-Italic", flags=64, start_idx=3)
        + _make_chars("xyz", "Times-Roman", start_idx=4)
    )
    assert _detected_text_styles(mixed) == []

    punct_only = (
        _make_chars("abc", "Times-Roman", start_idx=0)
        + _make_chars("()", "Times-Italic", flags=64, start_idx=3)
        + _make_chars("xyz", "Times-Roman", start_idx=5)
    )
    assert _detected_text_styles(punct_only) == []


def test_italic_block_type_gating_and_owned_styles_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = [PDFTextStyleLine((0.0, 0.0, 10.0, 10.0), "hello", (PDFTextStyleRange(0, 5, ("italic",)),), 0)]
    monkeypatch.setenv("DOCVORTEX_PDF_ITALIC_STYLES", "1")
    for allowed in (BlockType.TEXT, BlockType.REF_TEXT, RAW_CAPTION, BlockType.PAGE_FOOTNOTE):
        assert _filter_line_styles_for_block(sample, allowed)[0].style_ranges == (PDFTextStyleRange(0, 5, ("italic",)),)
    for blocked in (BlockType.PARAGRAPH_TITLE, BlockType.HEADER, BlockType.FOOTER):
        assert _filter_line_styles_for_block(sample, blocked)[0].style_ranges == ()
    # Owned fast path yields None when opt-in italic is enabled.
    assert detect_owned_style_lines(object(), [], [], {}) is None
