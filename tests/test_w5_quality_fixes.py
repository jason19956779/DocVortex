"""Targeted unit tests for Wave 5 DocVortex fixes (W5-2, W5-3, and G20 gold)."""

from __future__ import annotations

from docvortex.foundation._text import collect_attested_hyphen_compounds, resolve_text_line_boundary
from docvortex.options import LatexDelimitersConfig
from docvortex.postprocess.hybrid.stage1b import apply_stage1b_roles
from docvortex.render import RenderMode, render_markdown
from docvortex.render._internal.markdown.inline import render_inline_spans
from docvortex.render._internal.markdown.table import format_embedded_html, render_html_table
from docvortex.schema import HyperlinkSpan, MiddleJson, TextSpan


def _delimiters() -> LatexDelimitersConfig:
    return LatexDelimitersConfig()


def test_w5_2_table_eq_html_escape_gfm_escape_and_midtable_th() -> None:
    d = _delimiters()

    # 1. Raw < inside <eq> inside complex HTML table must be HTML-escaped.
    complex_html = "<table><tr><td colspan='2'><eq>p &lt; \\alpha</eq></td></tr><tr><td>1</td><td>2</td></tr></table>"
    out_complex = format_embedded_html(complex_html, asset_base_url="", delimiters=d)
    assert "&lt;" in out_complex and "< \\alpha" not in out_complex

    # 2. GFM cell escaping protects currency $, underscore _, and keeps pipes escaped.
    simple_html = "<table><tr><th>Metric</th><th>Cost</th></tr><tr><td>max_val_1</td><td>$10 to $20 (a|b)</td></tr></table>"
    out_simple = render_html_table(simple_html, asset_base_url="", delimiters=d)
    assert out_simple is not None
    assert r"max\_val\_1" in out_simple
    assert r"\$10 to \$20 (a\|b)" in out_simple

    # 3. Mid-table all-<th> row must NOT be hoisted above row 0.
    mid_th_html = (
        "<table><tr><td>Title</td><td>Value</td></tr><tr><th>Group B</th><th></th></tr><tr><td>x</td><td>1</td></tr></table>"
    )
    out_mid = render_html_table(mid_th_html, asset_base_url="", delimiters=d)
    assert out_mid is not None
    assert "<table" in out_mid.lower()
    assert out_mid.index("Title") < out_mid.index("Group B") < out_mid.index("<td>x</td>")


def test_w5_2_emphasis_flanking_fallback() -> None:
    d = _delimiters()
    # Punctuation-ending bold directly touching alphanumeric neighbor -> HTML <strong>.
    spans_touch = [TextSpan(type="text", content="Note:", styles=["bold"]), TextSpan(type="text", content="text")]
    assert render_inline_spans(spans_touch, d) == "<strong>Note:</strong>text"
    # Normal space-separated bold keeps Markdown **.
    spans_space = [TextSpan(type="text", content="Note:", styles=["bold"]), TextSpan(type="text", content=" text")]
    assert render_inline_spans(spans_space, d) == "**Note:** text"
    # Adjacent HyperlinkSpan renders as [label](url), so neighboring bold punctuation must stay Markdown **.
    spans_link_adj = [
        HyperlinkSpan(
            type="hyperlink",
            url="https://example.org/s1",
            content=[TextSpan(type="text", content="S1 Appendix", styles=["bold"])],
        ),
        TextSpan(type="text", content=". Heatmap", styles=["bold"]),
    ]
    assert render_inline_spans(spans_link_adj, d) == "[**S1 Appendix**](https://example.org/s1)**. Heatmap**"
    # Paired bold spans straddling an unstyled inline token propagate HTML <strong> consistently.
    spans_paired = [
        TextSpan(type="text", content="• "),
        TextSpan(type="text", content="Instrumental Factors (", styles=["bold"]),
        TextSpan(type="text", content="Γ(𝑥)"),
        TextSpan(type="text", content="):", styles=["bold"]),
        TextSpan(type="text", content=" Affect"),
    ]
    assert render_inline_spans(spans_paired, d) == "• <strong>Instrumental Factors (</strong>Γ(𝑥)<strong>):</strong> Affect"
    # Normal parenthesized bold followed by comma keeps Markdown **.
    spans_paren_comma = [
        TextSpan(type="text", content=" and "),
        TextSpan(type="text", content="End-to-End Balancing (ICML 2022)", styles=["bold"]),
        TextSpan(type="text", content=", which"),
    ]
    assert render_inline_spans(spans_paren_comma, d) == " and **End-to-End Balancing (ICML 2022)**, which"


def test_w5_3_unicode_hard_hyphen_and_document_wide_attestation() -> None:
    # 1. U+2010 / U+2011 attested compound preserved; soft hyphen U+00AD stripped.
    compounds = collect_attested_hyphen_compounds(["A non\u2010linear model and high\u2011resolution map."])
    assert ("non", "linear") in compounds
    assert ("high", "resolution") in compounds
    assert resolve_text_line_boundary("non\u2010", next_content="linear", attested_compounds=compounds) == ("non\u2010", "")
    assert resolve_text_line_boundary("high\u2011", next_content="resolution", attested_compounds=compounds) == (
        "high\u2011",
        "",
    )
    assert resolve_text_line_boundary("algo\u00ad", next_content="rithm", attested_compounds=compounds) == ("algo", "")

    # 2. Cross-page attested compound preserved in render_markdown via planner.py.
    middle = MiddleJson.model_validate(
        {
            "schema": "docvortex.middle",
            "is_full_document": True,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "text",
                            "index": 0,
                            "bbox": [0.1, 0.1, 0.9, 0.2],
                            "content": [{"type": "text", "content": "We use high-resolution scans and high-"}],
                        }
                    ],
                },
                {
                    "page_idx": 1,
                    "blocks": [
                        {
                            "type": "text",
                            "index": 0,
                            "bbox": [0.1, 0.1, 0.9, 0.2],
                            "continues_prev": True,
                            "content": [{"type": "text", "content": "resolution grids."}],
                        }
                    ],
                },
            ],
        }
    )
    md = render_markdown(middle, mode=RenderMode.DEFAULT)
    assert "high-resolution grids." in md


def test_w5_3_stage1b_repeating_bands_without_body_pitch_and_g20_url_badge() -> None:
    pages = [
        {
            "page_idx": i,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.1, 0.03, 0.6, 0.06],
                    "lines": [{"bbox": [0.1, 0.03, 0.6, 0.06]}],
                    "content": [{"type": "text", "content": f"CONFIDENTIAL Q4 REPORT {i + 1}", "styles": []}],
                },
                {
                    "type": "text",
                    "index": 1,
                    "bbox": [0.863, 0.362, 0.925, 0.374],
                    "content": [
                        {
                            "type": "hyperlink",
                            "url": "http://www.annals.org",
                            "content": [{"type": "text", "content": "Annals.org", "styles": ["bold"]}],
                        }
                    ],
                },
                {
                    "type": "text",
                    "index": 2,
                    "bbox": [0.1, 0.337, 0.171, 0.354],
                    "content": [{"type": "text", "content": "Example", "styles": []}],
                },
            ],
        }
        for i in range(3)
    ]
    report = apply_stage1b_roles(pages, body_pitch=None, page_containers=None)
    # Repeating header demoted even when body_pitch is None.
    assert all(p["blocks"][0]["type"] == "header" for p in pages)
    # G20 0/10 side-margin bare URL badge demoted to footer without vector shading; Example stays visible text.
    assert pages[0]["blocks"][1]["type"] == "footer"
    assert any(r["reason"] == "side_margin_url_badge" for r in report["reclassified"])
    assert pages[0]["blocks"][2]["type"] == "text"
