"""Unit tests for Wave 7 DocVortex unseen-12 fixes (W7-1, W7-2)."""

from __future__ import annotations

from docvortex.options import LatexDelimitersConfig
from docvortex.postprocess.hybrid.stage1b import apply_stage1b_roles
from docvortex.render._internal.markdown.inline import render_inline_spans
from docvortex.schema import EquationInlineSpan, TextSpan


def test_w7_1_unwrap_citation_brackets_and_keep_math_intervals() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.1, 0.1, 0.9, 0.5],
                    "content": [
                        {"type": "text", "content": "attitudes ", "styles": []},
                        {"type": "equation_inline", "content": "[32]"},
                        {"type": "text", "content": ". Also ", "styles": []},
                        {"type": "equation_inline", "content": "[40-45]"},
                        {"type": "text", "content": " and ", "styles": []},
                        {"type": "equation_inline", "content": "[3, 33]"},
                        {"type": "text", "content": ". Unit interval ", "styles": []},
                        {"type": "equation_inline", "content": "[0, 1]"},
                        {"type": "text", "content": " and x ∈ ", "styles": []},
                        {"type": "equation_inline", "content": "[1, 2]"},
                    ],
                }
            ],
        }
    ]
    report = apply_stage1b_roles(pages, body_pitch=None)
    spans = pages[0]["blocks"][0]["content"]
    assert spans[1] == {"type": "text", "content": "[32]", "styles": []}
    assert spans[3] == {"type": "text", "content": "[40-45]", "styles": []}
    assert spans[5] == {"type": "text", "content": "[3, 33]", "styles": []}
    # Math intervals and operator-preceded brackets stay equation_inline.
    assert spans[7]["type"] == "equation_inline" and spans[7]["content"] == "[0, 1]"
    assert spans[9]["type"] == "equation_inline" and spans[9]["content"] == "[1, 2]"
    assert len(report["unwrapped_citations"]) == 3


def test_w7_1_unwrap_citation_cleans_adjacent_spaces() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.1, 0.1, 0.9, 0.5],
                    "content": [
                        {"type": "text", "content": "attitudes  ", "styles": []},
                        {"type": "equation_inline", "content": "[32]"},
                        {"type": "text", "content": " .", "styles": []},
                    ],
                }
            ],
        }
    ]
    report = apply_stage1b_roles(pages, body_pitch=None)
    spans = pages[0]["blocks"][0]["content"]
    assert spans == [
        {"type": "text", "content": "attitudes ", "styles": []},
        {"type": "text", "content": "[32]", "styles": []},
        {"type": "text", "content": ".", "styles": []},
    ]
    assert report["unwrapped_citations"] == ["0/0:[32]"]


def test_w7_1_demote_var_def_heading_and_spurious_single_cell_table() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "paragraph_title",
                    "index": 0,
                    "level": 2,
                    "bbox": [0.1, 0.2, 0.5, 0.23],
                    "content": [{"type": "text", "content": "e=is the acceptable sampling error", "styles": []}],
                },
                {
                    "type": "table",
                    "index": 1,
                    "bbox": [0.086, 0.882, 0.475, 0.91],
                    "content": [
                        {
                            "type": "table_caption",
                            "index": 11,
                            "bbox": [0.086, 0.868, 0.346, 0.882],
                            "content": [{"type": "text", "content": "The Deductive Research Approach", "styles": []}],
                        },
                        {
                            "type": "table_body",
                            "index": 12,
                            "bbox": [0.086, 0.882, 0.475, 0.91],
                            "content": (
                                "<table><tr><td>The deductive research approach is a systematic "
                                "methodology used in empirical</td></tr></table>"
                            ),
                        },
                    ],
                },
                {
                    "type": "table",
                    "index": 2,
                    "bbox": [0.1, 0.3, 0.9, 0.6],
                    "content": [
                        {
                            "type": "table_body",
                            "index": 2,
                            "bbox": [0.1, 0.3, 0.9, 0.6],
                            "content": (
                                "<table><tr><td>Give a title to the visual model.<br>"
                                "Choose horizontal or vertical layout</td></tr></table>"
                            ),
                        }
                    ],
                },
            ],
        }
    ]
    report = apply_stage1b_roles(pages, body_pitch=None)
    blks = pages[0]["blocks"]
    # Variable definition demoted from paragraph_title -> text (level popped).
    assert blks[0]["type"] == "text" and "level" not in blks[0]
    # Spurious 1x1 prose table split into [paragraph_title, text].
    assert blks[1]["type"] == "paragraph_title"
    assert blks[1]["content"][0]["content"] == "The Deductive Research Approach"
    assert blks[2]["type"] == "text"
    assert blks[2]["content"][0]["content"].endswith("used in empirical")
    assert blks[2]["lines"] == [{"bbox": [0.086, 0.882, 0.475, 0.91]}]
    # Boxed checklist containing <br> preserved as table.
    assert blks[3]["type"] == "table"
    assert len(report["demoted_single_cell_tables"]) == 1


def test_w7_2_inline_math_and_superscript_boundary_spaces() -> None:
    d = LatexDelimitersConfig()
    spans_eq = [
        TextSpan(type="text", content="increased  "),
        EquationInlineSpan(type="equation_inline", content="F(5,20)=52.72"),
        TextSpan(type="text", content=" . Next "),
        EquationInlineSpan(type="equation_inline", content="x"),
        TextSpan(type="text", content=" (see Fig. 1) and  "),
        EquationInlineSpan(type="equation_inline", content="y"),
        TextSpan(type="text", content="  , ok."),
    ]
    rendered = render_inline_spans(spans_eq, d)
    assert "increased $F(5,20)=52.72$. Next $x$ (see Fig. 1) and $y$, ok." == rendered

    spans_sup = [
        TextSpan(type="text", content="JOANNA E. M. SALE", styles=["bold"]),
        TextSpan(type="text", content="*", styles=["superscript"]),
        TextSpan(type="text", content=" , PhD"),
    ]
    assert render_inline_spans(spans_sup, d) == r"**JOANNA E. M. SALE**<sup>\*</sup>, PhD"
