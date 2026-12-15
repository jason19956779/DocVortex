"""Self-contained unit tests for Hybrid-mode paragraph linking and continuation resolvers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from docvortex.render import render_html, render_markdown
from docvortex.schema import ModelJson
from tools.replay_pdf_integrated import project
from tools.replay_pdf_paragraphs import _starts_list_or_heading_item

Block = dict[str, Any]


def _text(
    index: int,
    content: str | list[dict[str, Any]],
    *,
    y_top: float,
    x_left: float = 0.08,
    x_right: float = 0.49,
    first_x: float | None = None,
    last_x2: float | None = None,
    line_count: int = 3,
    line_height: float = 0.018,
) -> Block:
    spans = [{"type": "text", "content": content}] if isinstance(content, str) else content
    lines = []
    for i in range(line_count):
        lx0 = (first_x if first_x is not None else x_left) if i == 0 else x_left
        lx1 = (last_x2 if last_x2 is not None else x_right) if i == line_count - 1 else x_right
        ly0 = y_top + i * (line_height + 0.002)
        lines.append({"bbox": [lx0, ly0, lx1, ly0 + line_height]})
    return {
        "type": "text",
        "index": index,
        "bbox": [
            min(line["bbox"][0] for line in lines),
            lines[0]["bbox"][1],
            max(line["bbox"][2] for line in lines),
            lines[-1]["bbox"][3],
        ],
        "lines": lines,
        "content": spans,
    }


def _indented_anchor(index: int, y_top: float, x_left: float = 0.08, x_right: float = 0.49) -> Block:
    """Create a multi-line indented body paragraph to establish page indentation evidence."""
    return _text(
        index,
        "Independent indented body paragraph on this page.",
        y_top=y_top,
        x_left=x_left,
        x_right=x_right,
        first_x=x_left + 0.025,
        last_x2=x_left + 0.25,
        line_count=3,
    )


def _model(pages: list[list[Block]], page_index_map: list[int] | None = None) -> ModelJson:
    return ModelJson(
        pages=pages,
        page_index_map=page_index_map or [],
        metadata={"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2019) first demonstrated zero-shot transfer", False),
        ("1.5× relative to the English thresholds", False),
        ("15.6% over baseline", False),
        ("0.05 threshold value", False),
        ("1. Introduction", True),
        ("2.3 Methods", True),
        ("2) Second item", True),
        ("(1) First item", True),
        ("[1] Smith et al.", True),
        ("• Bullet point", True),
        ("A. Appendix section", True),
    ],
)
def test_starts_list_or_heading_item(text: str, expected: bool) -> None:
    assert _starts_list_or_heading_item(text) is expected


@pytest.mark.parametrize(
    ("prev_end", "next_start", "snippet"),
    [
        ("based on Transformer (Radford et al.", "2019) first demonstrated zero-shot transfer.", "Radford et al. 2019)"),
        ("into K independent sub-tasks; (2)", "Shared Context—propagating information.", "(2) Shared Context"),
    ],
)
def test_hybrid_links_indented_punctuation_and_digit_continuations(
    prev_end: str,
    next_start: str,
    snippet: str,
) -> None:
    p0 = [_text(0, prev_end, y_top=0.80, x_left=0.51, x_right=0.92)]
    p1 = [
        _text(0, next_start, y_top=0.08, x_left=0.08, x_right=0.49, last_x2=0.35),
        _indented_anchor(1, y_top=0.20),
    ]
    model = _model([p0, p1])

    base_mid, base_report = project(model, resolver_mode="disabled")
    assert not base_mid.pages[1].blocks[0].continues_prev
    assert base_report["paragraph_links"]["rescued"] == []

    hyb_mid, hyb_report = project(model, resolver_mode="hybrid")
    assert hyb_mid.pages[1].blocks[0].continues_prev is True
    assert hyb_report["paragraph_links"]["rescued"] == ["1/0"]
    assert snippet in render_markdown(hyb_mid)
    assert snippet in render_html(hyb_mid)


def test_hybrid_links_across_full_figure_page_with_digit_start() -> None:
    p0 = [_text(0, "a fixed scaling factor of approximately", y_top=0.80, x_left=0.51, x_right=0.92)]
    p1_figure = [
        {
            "type": "image",
            "index": 0,
            "bbox": [0.1, 0.1, 0.9, 0.85],
            "image_path": "fig.png",
        },
        {
            "type": "caption",
            "index": 1,
            "bbox": [0.1, 0.86, 0.9, 0.90],
            "content": [{"type": "text", "content": "Fig. 1. Full page diagram."}],
        },
    ]
    p2 = [
        _text(0, "1.5× relative to the English thresholds.", y_top=0.08, x_left=0.08, x_right=0.49, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    model = _model([p0, p1_figure, p2])

    base_mid, _ = project(model, resolver_mode="disabled")
    assert not base_mid.pages[2].blocks[0].continues_prev

    hyb_mid, hyb_report = project(model, resolver_mode="hybrid")
    assert hyb_mid.pages[2].blocks[0].continues_prev is True
    assert hyb_report["paragraph_links"]["rescued"] == ["2/0"]
    assert "approximately 1.5× relative" in render_markdown(hyb_mid)


def test_hybrid_allows_cross_page_continuation_below_top_table() -> None:
    p0 = [_text(0, "The method continues across the page", y_top=0.10, last_x2=0.49)]
    p1 = [
        {
            "type": "table",
            "index": 0,
            "bbox": [0.08, 0.08, 0.92, 0.50],
            "content": "<table><tr><td>A</td></tr></table>",
        },
        _text(1, "even when a top table shifts it down.", y_top=0.55, last_x2=0.30),
        _indented_anchor(2, y_top=0.65),
    ]
    model = _model([p0, p1])
    mid, report = project(model, resolver_mode="hybrid")
    assert mid.pages[1].blocks[1].continues_prev is True
    assert any(c["key"] == "1/1" and c["geometry_ok"] for c in report["paragraph_links"]["candidates"])


def test_state2_inter_sentence_continuation_not_vetoed_by_sentence_resolver() -> None:
    p0 = [_text(0, "All experiments were completed.", y_top=0.80)]
    p1 = [
        _text(0, "Let x denote the length parameter.", y_top=0.08, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    model = _model([p0, p1])
    calls: list[str] = []

    def always_separate(cand: Any) -> str:
        calls.append(cand.key)
        return "separate"

    mid, report = project(model, continuation_resolver=always_separate, resolver_mode="hybrid")
    assert mid.pages[1].blocks[0].continues_prev is True
    assert calls == []
    assert report["paragraph_links"]["decisions"][0]["source"] == "baseline"


@pytest.mark.parametrize(
    ("prev_end", "next_spans", "next_first_x"),
    [
        ("four complementary components:", [{"type": "text", "content": "Completeness.", "styles": ["bold"]}], 0.08),
        ("end of previous section.", [{"type": "text", "content": "2. Related Work"}], 0.08),
        ("end of previous paragraph.", [{"type": "text", "content": "2025 marked a new phase."}], 0.105),
        ("end of previous paragraph;", [{"type": "text", "content": "• First bullet item"}], 0.08),
    ],
)
def test_hybrid_hard_negatives_stay_separate_without_resolver(
    prev_end: str,
    next_spans: list[dict[str, Any]],
    next_first_x: float,
) -> None:
    p0 = [_text(0, prev_end, y_top=0.80)]
    p1 = [
        _text(0, next_spans, y_top=0.08, first_x=next_first_x, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    mid, report = project(_model([p0, p1]), resolver_mode="hybrid")
    assert not mid.pages[1].blocks[0].continues_prev
    assert report["paragraph_links"]["rescued"] == []


def test_unindented_page_uses_resolver_and_maps_uncertain_conservatively() -> None:
    p0 = [_text(0, "The experiment was completed.", y_top=0.80)]
    p1 = [_text(0, "2025 marked a new phase.", y_top=0.08, last_x2=0.30)]
    model = _model([p0, p1])
    original = model.to_dict()

    mid_none, _ = project(model, resolver_mode="hybrid")
    assert not mid_none.pages[1].blocks[0].continues_prev

    mid_unc, _ = project(model, continuation_resolver=lambda _: "uncertain", resolver_mode="hybrid")
    assert not mid_unc.pages[1].blocks[0].continues_prev

    mid_cont, report_cont = project(
        model,
        continuation_resolver=lambda _: {"decision": "continue", "score": 0.91, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert mid_cont.pages[1].blocks[0].continues_prev is True
    assert report_cont["paragraph_links"]["decisions"][0]["source"] == "mock-sat"
    assert model.to_dict() == original


def test_resolver_only_mode_bypasses_deterministic_indentation_rescue() -> None:
    p0 = [_text(0, "GPT-2 (Radford et al.", y_top=0.80)]
    p1 = [
        _text(0, "2019) first demonstrated transfer.", y_top=0.08, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    model = _model([p0, p1])
    called: list[str] = []

    def reject(cand: Any) -> str:
        called.append(cand.key)
        return "separate"

    mid, report = project(model, continuation_resolver=reject, resolver_mode="resolver_only")
    assert called == ["1/0"]
    assert not mid.pages[1].blocks[0].continues_prev
    assert report["paragraph_links"]["rescued"] == []


def test_hybrid_does_not_rescue_bullet_item_on_indented_page() -> None:
    p0 = [_text(0, "The pipeline includes:", y_top=0.80)]
    p1 = [
        _text(0, "• First bullet item", y_top=0.08, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    mid, report = project(_model([p0, p1]), resolver_mode="hybrid")
    assert not mid.pages[1].blocks[0].continues_prev
    assert report["paragraph_links"]["rescued"] == []


def test_single_line_continuation_across_figure_page_with_lookahead() -> None:
    p0 = [_text(0, "a fixed scaling factor of approximately", y_top=0.80, line_count=3)]
    p1_figure = [
        {
            "type": "image",
            "index": 0,
            "bbox": [0.1, 0.1, 0.9, 0.85],
            "image_path": "fig.png",
        },
        {
            "type": "caption",
            "index": 1,
            "bbox": [0.1, 0.86, 0.9, 0.90],
            "content": [{"type": "text", "content": "Fig. 1. Plate."}],
        },
    ]
    p2 = [
        _text(0, "1.5× relative to English.", y_top=0.08, line_count=1, x_left=0.08, x_right=0.35),
        _text(1, "Aligned continuation line one and line two.", y_top=0.12, line_count=4, first_x=0.105, last_x2=0.30),
    ]
    mid, report = project(_model([p0, p1_figure, p2]), resolver_mode="hybrid")
    assert mid.pages[2].blocks[0].continues_prev is True
    assert report["paragraph_links"]["rescued"] == ["2/0"]


def test_barrier_between_blocks_prevents_candidate_and_reachability_leak() -> None:
    p0 = [
        _text(0, "GPT-2 (Radford et al.", y_top=0.60),
        {
            "type": "paragraph_title",
            "index": 1,
            "bbox": [0.08, 0.72, 0.45, 0.75],
            "content": [{"type": "text", "content": "Section"}],
        },
    ]
    p1 = [
        _text(0, "2019) first demonstrated transfer.", y_top=0.08, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    mid, report = project(_model([deepcopy(p0), deepcopy(p1)]), resolver_mode="hybrid")
    assert not mid.pages[1].blocks[0].continues_prev
    assert report["paragraph_links"]["candidates"] == []


def test_narrow_column_guard_blocks_catalog_label_merge() -> None:
    p0 = [_text(0, "Grade 8 Mathematics:", y_top=0.80, x_left=0.132, x_right=0.238, line_count=2)]
    p1 = [
        _text(0, "Level II", y_top=0.08, x_left=0.259, x_right=0.315, line_count=2),
        _text(1, "Course catalog description.", y_top=0.18, x_left=0.259, x_right=0.50, first_x=0.28, line_count=3),
    ]
    model = _model([p0, p1])
    called: list[str] = []

    def always_continue(cand: Any) -> dict[str, Any]:
        called.append(cand.key)
        return {"decision": "continue", "p_boundary": 0.01, "model": "mock-sat"}

    mid, report = project(model, continuation_resolver=always_continue, resolver_mode="hybrid")
    assert not mid.pages[1].blocks[0].continues_prev
    assert called == []
    assert report["paragraph_links"]["decisions"][0]["source"] == "narrow_column_rejected"


def test_ragged_right_neural_rescue_and_counterexamples() -> None:
    # Positive: ragged-right near-full wrap (fill ~0.92), lowercase continuation -> rescued
    p0_pos = [_text(0, "Given a research goal specified in", y_top=0.80, x_left=0.08, x_right=0.92, last_x2=0.85, line_count=4)]
    p1_pos = [
        _text(0, "natural language, the system synthesizes hypotheses.", y_top=0.08, x_left=0.08, x_right=0.92, last_x2=0.60, line_count=3),
    ]
    mid_pos, report_pos = project(
        _model([p0_pos, p1_pos]),
        continuation_resolver=lambda _: {"decision": "continue", "p_boundary": 0.0, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert mid_pos.pages[1].blocks[0].continues_prev is True
    assert "mock-sat_relaxed" in report_pos["paragraph_links"]["decisions"][0]["source"]

    # Counterexample: colon + bold start with fill ~0.92 stays separate without calling resolver
    p0_neg = [_text(0, "along four complementary components:", y_top=0.80, x_left=0.08, x_right=0.92, last_x2=0.85, line_count=4)]
    p1_neg = [
        _text(
            0,
            [{"type": "text", "content": "Completeness.", "styles": ["bold"]}],
            y_top=0.08,
            x_left=0.08,
            x_right=0.92,
            last_x2=0.60,
            line_count=3,
        ),
    ]
    called: list[str] = []

    def track_calls(cand: Any) -> str:
        called.append(cand.key)
        return "continue"

    mid_neg, report_neg = project(_model([p0_neg, p1_neg]), continuation_resolver=track_calls, resolver_mode="hybrid")
    assert not mid_neg.pages[1].blocks[0].continues_prev
    assert called == []
    assert report_neg["paragraph_links"]["decisions"][0]["source"] == "geometry_rejected"


def test_single_line_tail_neural_rescue_and_uppercase_rejection() -> None:
    # Positive: 1-line lowercase continuation without lookahead rescued when p_boundary <= 0.10
    p0 = [_text(0, "The checker validates the schema. Cases are", y_top=0.80, x_left=0.08, x_right=0.92, line_count=2)]
    p1 = [_text(0, "in Appendix G and F.", y_top=0.08, x_left=0.08, x_right=0.35, line_count=1)]
    mid, report = project(
        _model([p0, p1]),
        continuation_resolver=lambda _: {"decision": "continue", "p_boundary": 0.01, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert mid.pages[1].blocks[0].continues_prev is True
    assert "mock-sat_single_line" in report["paragraph_links"]["decisions"][0]["source"]

    # Threshold guard: p_boundary = 0.20 > 0.10 rejected on single-line tail
    mid_hi, report_hi = project(
        _model([deepcopy(p0), deepcopy(p1)]),
        continuation_resolver=lambda _: {"decision": "continue", "p_boundary": 0.20, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert not mid_hi.pages[1].blocks[0].continues_prev
    assert report_hi["paragraph_links"]["decisions"][0]["source"].endswith(":threshold")

    # Counterexample: uppercase 1-line block ("Non-buggy nodes") rejected even with p_boundary=0.0
    p1_upper = [_text(0, "Non-buggy nodes", y_top=0.08, x_left=0.08, x_right=0.35, line_count=1)]
    mid_up, report_up = project(
        _model([deepcopy(p0), p1_upper]),
        continuation_resolver=lambda _: {"decision": "continue", "p_boundary": 0.0, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert not mid_up.pages[1].blocks[0].continues_prev
    assert report_up["paragraph_links"]["decisions"][0]["source"] == "geometry_rejected"


def test_baseline_low_fill_and_high_confidence_neural_vetoes() -> None:
    # Case A: multi-line baseline join where right-aligned footer has fill ~0.20 -> baseline_low_fill_veto
    p0_footer = _text(0, "These measure whether", y_top=0.80, x_left=0.08, x_right=0.92, last_x2=0.92, line_count=3)
    p0_footer["lines"][-1]["bbox"][0] = 0.75  # right-aligned short line (fill ~0.20 < 0.50)
    p1_cont = [_text(0, "an agent reaches a goal.", y_top=0.08, x_left=0.08, x_right=0.92, last_x2=0.50, line_count=3)]
    mid_base, _ = project(_model([[deepcopy(p0_footer)], deepcopy(p1_cont)]), resolver_mode="disabled")
    assert mid_base.pages[1].blocks[0].continues_prev is True

    mid_hyb, rep_hyb = project(_model([[deepcopy(p0_footer)], deepcopy(p1_cont)]), resolver_mode="hybrid")
    assert not mid_hyb.pages[1].blocks[0].continues_prev
    assert rep_hyb["paragraph_links"]["decisions"][0]["source"] == "baseline_low_fill_veto"

    # Case B: baseline join on caption misclassified as text -> high-confidence resolver veto (p_boundary >= 0.85)
    p0_cap = [_text(0, "ex ante which seeds will eventually", y_top=0.80, x_left=0.08, x_right=0.92, line_count=3)]
    p1_cap = [
        _text(0, "Fig. 1 Measured versus predicted yields.", y_top=0.08, x_left=0.08, x_right=0.92, last_x2=0.60, line_count=3),
        _indented_anchor(1, y_top=0.20, x_left=0.08, x_right=0.92),
    ]
    mid_cap_base, _ = project(_model([deepcopy(p0_cap), deepcopy(p1_cap)]), resolver_mode="disabled")
    assert mid_cap_base.pages[1].blocks[0].continues_prev is True

    mid_sat, rep_sat = project(
        _model([p0_cap, p1_cap]),
        continuation_resolver=lambda _: {"decision": "separate", "p_boundary": 0.91, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert not mid_sat.pages[1].blocks[0].continues_prev
    assert rep_sat["paragraph_links"]["decisions"][0]["source"] == "resolver_baseline_veto"


def test_neural_priority_on_non_sentence_stop_over_indentation_rule() -> None:
    # Pattern like doc-18: abstract DOI ending in ')' before indented opening body paragraph
    p0 = [_text(0, "Available at https://doi.org/10.1000/xyz)", y_top=0.80)]
    p1 = [
        _text(0, "Introduction and background context.", y_top=0.08, last_x2=0.30),
        _indented_anchor(1, y_top=0.20),
    ]
    mid_hyb, _ = project(_model([deepcopy(p0), deepcopy(p1)]), resolver_mode="hybrid")
    assert mid_hyb.pages[1].blocks[0].continues_prev is True

    # With neural resolver active on non-sentence stop (')'), resolver's 'separate' overrides deterministic indent rescue
    mid_sat, rep_sat = project(
        _model([deepcopy(p0), deepcopy(p1)]),
        continuation_resolver=lambda _: {"decision": "separate", "p_boundary": 0.97, "model": "mock-sat"},
        resolver_mode="hybrid",
    )
    assert not mid_sat.pages[1].blocks[0].continues_prev
    assert rep_sat["paragraph_links"]["decisions"][0]["source"] == "mock-sat"


def test_same_candidate_filtered_veto_allows_adjudication() -> None:
    from tools.replay_pdf_paragraphs import extract_paragraph_candidates, resolve_paragraph_continuations

    p0 = [_text(0, "unit conversions for percentages, ranges, and K, M,", y_top=0.80, x_left=0.08, x_right=0.92, line_count=2)]
    p1 = [_text(1, "and B suffixes in tabular values.", y_top=0.08, x_left=0.08, x_right=0.92, line_count=4)]
    pages = [{"page_idx": 0, "blocks": deepcopy(p0)}, {"page_idx": 1, "blocks": deepcopy(p1)}]
    full = {"1/1": {"candidate": "0/0", "reason": "accepted", "join": "0/0"}}
    filtered = {"1/1": {"candidate": "0/0", "reason": "predicate_rejected", "join": None}}

    candidates = extract_paragraph_candidates(pages, set(), full, filtered)
    assert len(candidates) == 1
    rep = resolve_paragraph_continuations(
        pages,
        candidates,
        full=full,
        filtered=filtered,
        resolver=lambda _: {"decision": "continue", "p_boundary": 0.0, "model": "mock-sat"},
        mode="hybrid",
    )
    assert pages[1]["blocks"][0]["continues_prev"] is True
    assert rep["rescued"] == ["1/1"]

    # Real filtered mismatch (different candidate predecessor) must still stay strictly vetoed
    pages_diff = [{"page_idx": 0, "blocks": deepcopy(p0)}, {"page_idx": 1, "blocks": deepcopy(p1)}]
    filtered_diff = {"1/1": {"candidate": "0/99", "reason": "predicate_rejected", "join": None}}
    rep_diff = resolve_paragraph_continuations(
        pages_diff,
        candidates,
        full=full,
        filtered=filtered_diff,
        resolver=lambda _: {"decision": "continue", "p_boundary": 0.0, "model": "mock-sat"},
        mode="hybrid",
    )
    assert "continues_prev" not in pages_diff[1]["blocks"][0]
    assert rep_diff["decisions"][0]["source"] == "filtered_veto"
