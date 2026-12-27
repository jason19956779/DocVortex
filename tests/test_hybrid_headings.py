"""Unit and integration tests for deterministic Hybrid multi-level heading hierarchy."""

from __future__ import annotations

from typing import Any

from docvortex.postprocess.hybrid import (
    apply_hybrid_heading_hierarchy,
    compute_outline_base_level,
    project_hybrid_middle_json,
)
from docvortex.render.contracts import RenderMode
from docvortex.render.markdown import render_markdown
from docvortex.schema import ModelJson


def _heading(
    text: str,
    *,
    btype: str = "paragraph_title",
    bbox: tuple[float, float, float, float] = (0.1, 0.1, 0.6, 0.12),
    line_height: float | None = None,
) -> dict[str, Any]:
    """Build a minimal raw heading block dict."""
    if line_height is not None:
        bbox = (bbox[0], bbox[1], bbox[2], bbox[1] + line_height)
    return {
        "type": btype,
        "bbox": list(bbox),
        "lines": [{"bbox": list(bbox)}],
        "content": [{"type": "text", "content": text}],
    }


def _pages(*blocks_per_page: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap per-page block lists into raw page dicts."""
    return [{"page_idx": idx, "blocks": list(blocks)} for idx, blocks in enumerate(blocks_per_page)]


def test_decimal_and_appendix_numbering_levels() -> None:
    """Decimal and appendix prefixes map deterministically to H2..H5 without misparsing years/percents."""
    pages = _pages(
        [
            _heading("Title", btype="doc_title"),
            _heading("1 Introduction"),
            _heading("1.1 Background"),
            _heading("1.1.1 Prior work"),
            _heading("1.1.1.1 Details"),
            _heading("A.1 Appendix Setup"),
            _heading("A.1.2 Extra Table"),
            _heading("2024 Annual Report"),
            _heading("100% Coverage"),
            _heading("0 Zero Case"),
        ]
    )
    summary = apply_hybrid_heading_hierarchy(pages)
    levels = [block["level"] for block in pages[0]["blocks"]]
    assert levels == [1, 2, 3, 4, 5, 3, 4, 2, 2, 2]
    assert summary["heading_count"] == 10
    assert summary["by_source"]["numbering"] == 6


def test_roman_and_alpha_section_hierarchy_and_non_ieee_counterexample() -> None:
    """Alpha prefixes become H3 only in Roman-section (IEEE) documents; standalone A. Proof stays H2."""
    ieee = _pages(
        [
            _heading("I. INTRODUCTION"),
            _heading("II. EXPERIMENT 1"),
            _heading("A. METHOD"),
            _heading("B. RESULTS"),
        ]
    )
    apply_hybrid_heading_hierarchy(ieee)
    assert [b["level"] for b in ieee[0]["blocks"]] == [2, 2, 3, 3]

    non_ieee = _pages([_heading("Introduction"), _heading("A. Proof")])
    apply_hybrid_heading_hierarchy(non_ieee)
    assert [b["level"] for b in non_ieee[0]["blocks"]] == [2, 2]


def test_outline_base_level_normalization() -> None:
    """Single-root publisher outlines and doc-title-prefixed outlines offset H2 to min_lvl + 1."""
    single_root = [
        {"title": "Paper Title", "level": 0, "page_idx": 0},
        {"title": "Introduction", "level": 1, "page_idx": 0},
        {"title": "Outcomes", "level": 2, "page_idx": 1},
    ]
    assert compute_outline_base_level(single_root) == 1

    arxiv_multi_root = [
        {"title": "Introduction", "level": 0, "page_idx": 0},
        {"title": "Related Work", "level": 0, "page_idx": 1},
        {"title": "Datasets", "level": 1, "page_idx": 1},
    ]
    assert compute_outline_base_level(arxiv_multi_root) == 0

    frontiers = [
        {"title": "Research on Panoramic Virtual Learning Environments", "level": 0, "page_idx": 0},
        {"title": "1 Introduction", "level": 1, "page_idx": 0},
        {"title": "References", "level": 0, "page_idx": 5},
    ]
    assert compute_outline_base_level(frontiers, {"research on panoramic virtual learning environments"}) == 1

    offset_flat = [
        {"title": "Section One", "level": 1, "page_idx": 0},
        {"title": "Section Two", "level": 1, "page_idx": 1},
    ]
    assert compute_outline_base_level(offset_flat) == 1


def test_numbering_overrides_flattened_publisher_outline() -> None:
    """Explicit 1.1.1 numbering yields H4 even when publisher outline flattens it under level=2."""
    pages = _pages(
        [
            _heading("Paper Title", btype="doc_title"),
            _heading("1 Introduction"),
            _heading("1.1 Context"),
            _heading("1.1.1 Detail"),
        ]
    )
    outline = [
        {"title": "Paper Title", "level": 0, "page_idx": 0},
        {"title": "1 Introduction", "level": 1, "page_idx": 0},
        {"title": "1.1 Context", "level": 2, "page_idx": 0},
        {"title": "1.1.1 Detail", "level": 2, "page_idx": 0},
    ]
    apply_hybrid_heading_hierarchy(pages, pdf_outline=outline)
    assert [b["level"] for b in pages[0]["blocks"]] == [1, 2, 3, 4]


def test_concatenated_outline_suffix_and_duplicate_title_disambiguation() -> None:
    """Concatenated parent-child bookmarks strip child suffixes and duplicate titles prefer shallowest."""
    pages = _pages(
        [
            _heading("Background"),
            _heading("The synthesis"),
            _heading("Initial formulation of the synthesis"),
            _heading("Deep Child"),
        ]
    )
    outline = [
        {"title": "Root Paper", "level": 0, "page_idx": 0},
        {"title": "Abstract", "level": 1, "page_idx": 0},
        {"title": "Background", "level": 2, "page_idx": 0},  # run-in inside Abstract
        {"title": "Background", "level": 1, "page_idx": 0},  # actual body section heading
        {"title": "The synthesisInitial formulation of the synthesis", "level": 1, "page_idx": 0},
        {"title": "Initial formulation of the synthesis", "level": 2, "page_idx": 0},
        {"title": "Deep Child", "level": 4, "page_idx": 0},  # gap from H3 -> clamped to H4
    ]
    summary = apply_hybrid_heading_hierarchy(pages, pdf_outline=outline)
    assert [b["level"] for b in pages[0]["blocks"]] == [2, 2, 3, 4]
    assert summary["clamped_skips"] == 1


def test_allcaps_fallback_and_counterexamples() -> None:
    """ALL-CAPS major headings nest mixed-case subsections only without outlines/numbering and with full height."""
    valid = _pages(
        [
            _heading("METHODS", line_height=0.020),
            _heading("Setting", line_height=0.017),
            _heading("Population", line_height=0.017),
            _heading("RESULTS", line_height=0.020),
            _heading("Outcomes", line_height=0.017),
        ]
    )
    summary = apply_hybrid_heading_hierarchy(valid)
    assert summary["used_allcaps_tier"] is True
    assert [b["level"] for b in valid[0]["blocks"]] == [2, 3, 3, 2, 3]

    # Tiny badges (OPEN ACCESS / KEYWORDS) fail the height ratio check -> stay flat H2.
    tiny_badges = _pages(
        [
            _heading("OPEN ACCESS", line_height=0.008),
            _heading("KEYWORDS", line_height=0.008),
            _heading("Introduction", line_height=0.017),
            _heading("Methods", line_height=0.017),
        ]
    )
    apply_hybrid_heading_hierarchy(tiny_badges)
    assert [b["level"] for b in tiny_badges[0]["blocks"]] == [2, 2, 2, 2]

    # Presence of any numbered heading disables the ALL-CAPS heuristic.
    with_num = _pages(
        [
            _heading("METHODS", line_height=0.020),
            _heading("RESULTS", line_height=0.020),
            _heading("1 Overview", line_height=0.018),
            _heading("Discussion", line_height=0.018),
        ]
    )
    summary_num = apply_hybrid_heading_hierarchy(with_num)
    assert summary_num["used_allcaps_tier"] is False
    assert [b["level"] for b in with_num[0]["blocks"]] == [2, 2, 2, 2]

    # Presence of any in-range outline disables the ALL-CAPS heuristic.
    with_outline = _pages(
        [
            _heading("METHODS", line_height=0.020),
            _heading("RESULTS", line_height=0.020),
            _heading("Setting", line_height=0.018),
            _heading("Population", line_height=0.018),
        ]
    )
    summary_out = apply_hybrid_heading_hierarchy(
        with_outline, pdf_outline=[{"title": "Unmatched", "level": 0, "page_idx": 0}]
    )
    assert summary_out["used_allcaps_tier"] is False
    assert [b["level"] for b in with_outline[0]["blocks"]] == [2, 2, 2, 2]


def test_project_hybrid_middle_json_reads_audit_extension_and_renders_markdown() -> None:
    """project_hybrid_middle_json picks up extensions['docvortex_pdf_audit']['pdf_outline'] automatically."""
    model = ModelJson(
        pages=[
            [
                {
                    "type": "doc_title",
                    "bbox": [0.1, 0.05, 0.9, 0.09],
                    "lines": [{"bbox": [0.1, 0.05, 0.9, 0.09]}],
                    "content": [{"type": "text", "content": "Sample Study"}],
                },
                {
                    "type": "paragraph_title",
                    "bbox": [0.1, 0.12, 0.5, 0.14],
                    "lines": [{"bbox": [0.1, 0.12, 0.5, 0.14]}],
                    "content": [{"type": "text", "content": "Methods"}],
                },
                {
                    "type": "paragraph_title",
                    "bbox": [0.1, 0.18, 0.5, 0.20],
                    "lines": [{"bbox": [0.1, 0.18, 0.5, 0.20]}],
                    "content": [{"type": "text", "content": "Participants"}],
                },
                {
                    "type": "paragraph_title",
                    "bbox": [0.1, 0.24, 0.6, 0.26],
                    "lines": [{"bbox": [0.1, 0.24, 0.6, 0.26]}],
                    "content": [{"type": "text", "content": "2.1.1 Inclusion Criteria"}],
                },
            ]
        ],
        page_index_map=[0],
        metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
        extensions={
            "docvortex_pdf_audit": {
                "version": 1,
                "pages_scanned": 1,
                "hidden_text_anomalies": [],
                "pdf_outline": [
                    {"title": "Sample Study", "level": 0, "page_idx": 0},
                    {"title": "Methods", "level": 1, "page_idx": 0},
                    {"title": "Participants", "level": 2, "page_idx": 0},
                ],
            }
        },
    )
    middle, report = project_hybrid_middle_json(model, continuation_resolver=None, resolver_mode="hybrid")
    assert [b.level for b in middle.pages[0].blocks] == [1, 2, 3, 4]
    assert report["headings"]["outline_base_level"] == 1
    md = render_markdown(middle, mode=RenderMode.DEFAULT)
    assert "# Sample Study" in md
    assert "## Methods" in md
    assert "### Participants" in md
    assert "#### 2.1.1 Inclusion Criteria" in md


def test_ieee_three_tier_numbering_and_skip_clamp() -> None:
    """IEEE 1) sub-subheadings map to H4 under A. (H3) and clamp safely when skipping from I. (H2)."""
    ieee = _pages(
        [
            _heading("I. INTRODUCTION"),
            _heading("1) ORPHAN SUBITEM"),
            _heading("II. EXPERIMENT"),
            _heading("A. METHOD"),
            _heading("1) PARTICIPANTS"),
            _heading("2) APPARATUS"),
        ]
    )
    summary = apply_hybrid_heading_hierarchy(ieee)
    assert [b["level"] for b in ieee[0]["blocks"]] == [2, 3, 2, 3, 4, 4]
    assert summary["clamped_skips"] == 1


def test_cjk_outline_matching_and_single_roman_guard() -> None:
    """CJK headings match PDF outlines under Unicode normalization; one Roman heading keeps A. at H2."""
    cjk_pages = _pages(
        [
            _heading("研究论文标题", btype="doc_title"),
            _heading("基于LLM的方法"),
            _heading("实验设置"),
            _heading("基于LLM的实验"),
        ]
    )
    outline = [
        {"title": "研究论文标题", "level": 0, "page_idx": 0},
        {"title": "基于LLM的方法", "level": 1, "page_idx": 0},
        {"title": "实验设置", "level": 2, "page_idx": 0},
        {"title": "基于LLM的实验", "level": 1, "page_idx": 0},
    ]
    summary = apply_hybrid_heading_hierarchy(cjk_pages, pdf_outline=outline)
    assert [b["level"] for b in cjk_pages[0]["blocks"]] == [1, 2, 3, 2]
    assert summary["by_source"]["outline"] == 3

    single_roman = _pages([_heading("I. Overview"), _heading("A. Appendix")])
    apply_hybrid_heading_hierarchy(single_roman)
    assert [b["level"] for b in single_roman[0]["blocks"]] == [2, 2]

