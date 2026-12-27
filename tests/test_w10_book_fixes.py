"""Unit tests for Wave 10 book-holdout fixes (URL trailing punct and Roman/hyphenated captions)."""

from __future__ import annotations

from docvortex.foundation._text import resolve_text_line_boundary
from docvortex.postprocess.hybrid.stage1b import apply_stage1b_roles


def test_url_trailing_punctuation_keeps_space() -> None:
    prev, sep = resolve_text_line_boundary(
        "Visit https://www.wits.ac.za/linkcentre/,",
        next_content="building research",
    )
    assert prev == "Visit https://www.wits.ac.za/linkcentre/,"
    assert sep == " "

    prev_wrap, sep_wrap = resolve_text_line_boundary(
        "https://example.com/",
        next_content="path/to/doc",
    )
    assert prev_wrap == "https://example.com/"
    assert sep_wrap == ""


def test_stage1b_isolates_roman_and_hyphenated_captions() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.1, 0.3, 0.4, 0.4],
                    "content": [{"type": "text", "content": "Figure I–1: Overall view of Pruitt-Igoe.", "styles": []}],
                    "lines": [{"bbox": [0.1, 0.3, 0.4, 0.32]}],
                },
                {
                    "type": "text",
                    "index": 1,
                    "bbox": [0.1, 0.5, 0.4, 0.6],
                    "content": [{"type": "text", "content": "Table 4.2: Summary metrics across cohorts.", "styles": []}],
                    "lines": [{"bbox": [0.1, 0.5, 0.4, 0.52]}],
                },
            ],
        }
    ]
    report = apply_stage1b_roles(pages, body_pitch=0.02)
    reasons = {r["id"]: r["reason"] for r in report["isolated"]}
    assert reasons["0/0"] == "strict_caption_lead"
    assert reasons["0/1"] == "strict_caption_lead"
