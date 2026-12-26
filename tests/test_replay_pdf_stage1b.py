"""Unit and counterexample tests for deterministic Stage 1B role & container profiling."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from docvortex.render import render_markdown
from docvortex.schema import BlockType, ContinuationTarget, ModelJson
from tools.replay_pdf_integrated import project
from tools.replay_pdf_stage1b import apply_stage1b_roles, extract_shaded_container_rects

Block = dict[str, Any]


def _text_block(
    index: int,
    content: str,
    *,
    bbox: list[float],
    pitch: float = 0.015,
    line_count: int = 4,
) -> Block:
    x0, y0, x1, y1 = bbox
    if line_count <= 1:
        lines = [{"bbox": [x0, y0, x1, y1]}]
    else:
        step = pitch
        line_h = min(pitch * 0.85, (y1 - y0) / max(line_count, 1))
        lines = [{"bbox": [x0, y0 + i * step, x1, y0 + i * step + line_h]} for i in range(line_count)]
    return {
        "type": "text",
        "index": index,
        "bbox": bbox,
        "lines": lines,
        "content": [{"type": "text", "content": content, "styles": []}],
    }


def _body_page_blocks(page_prefix: str = "Body") -> list[Block]:
    return [
        _text_block(0, f"{page_prefix} paragraph one line.", bbox=[0.08, 0.14, 0.48, 0.22], pitch=0.016, line_count=4),
        _text_block(1, f"{page_prefix} paragraph two line.", bbox=[0.52, 0.14, 0.92, 0.22], pitch=0.016, line_count=4),
    ]


def test_signal1_repeating_footer_and_same_band_1line_propagation() -> None:
    pages: list[dict[str, Any]] = [
        {
            "page_idx": 0,
            "blocks": [
                *_body_page_blocks("P0"),
                _text_block(2, "Main prose continues so they", bbox=[0.36, 0.72, 0.92, 0.88], pitch=0.016, line_count=8),
                _text_block(3, "173/Administrative Science Quarterly", bbox=[0.36, 0.896, 0.80, 0.911], line_count=1),
            ],
        },
        {
            "page_idx": 1,
            "blocks": [
                _text_block(0, "can foster a renewed clarity.", bbox=[0.36, 0.076, 0.92, 0.21], pitch=0.016, line_count=8),
                _text_block(1, "174/ASQ, June 2004", bbox=[0.366, 0.896, 0.527, 0.910], line_count=1),
            ],
        },
        {
            "page_idx": 2,
            "blocks": [
                *_body_page_blocks("P2"),
                _text_block(2, "175/ASQ, June 2004", bbox=[0.364, 0.897, 0.523, 0.910], line_count=1),
            ],
        },
    ]

    rep = apply_stage1b_roles(pages, body_pitch=0.016)
    reclassified_ids = {r["id"]: r for r in rep["reclassified"]}
    assert reclassified_ids["0/3"]["new_type"] == BlockType.FOOTER
    assert reclassified_ids["0/3"]["reason"] == "repeating_band_1line"
    assert reclassified_ids["1/1"]["new_type"] == BlockType.FOOTER
    assert reclassified_ids["2/2"]["new_type"] == BlockType.FOOTER
    # Non-margin body blocks must never be touched even if text happened to match elsewhere
    assert pages[0]["blocks"][2]["type"] == BlockType.TEXT


def test_signal1_swallowed_footer_detected_without_deleting_body_text() -> None:
    pages: list[dict[str, Any]] = [
        {
            "page_idx": 0,
            "blocks": [
                *_body_page_blocks("P0"),
                _text_block(
                    2,
                    "These measure whether Manuscript submitted to ACM",
                    bbox=[0.115, 0.78, 0.825, 0.844],
                    pitch=0.017,
                    line_count=4,
                ),
            ],
        },
        {
            "page_idx": 1,
            "blocks": [
                *_body_page_blocks("P1"),
                _text_block(2, "Manuscript submitted to ACM", bbox=[0.176, 0.83, 0.325, 0.844], line_count=1),
            ],
        },
        {
            "page_idx": 2,
            "blocks": [
                *_body_page_blocks("P2"),
                _text_block(2, "Manuscript submitted to ACM", bbox=[0.176, 0.83, 0.325, 0.844], line_count=1),
            ],
        },
    ]
    rep = apply_stage1b_roles(pages, body_pitch=0.016)
    assert rep["swallowed_footers"] == ["0/2"]
    assert pages[0]["blocks"][2]["type"] == BlockType.TEXT
    reclassified = {r["id"] for r in rep["reclassified"]}
    assert {"1/2", "2/2"} <= reclassified


def test_signal2_strict_captions_diagram_labels_and_prose_counterexamples() -> None:
    pages: list[dict[str, Any]] = [
        {
            "page_idx": 0,
            "blocks": [
                *_body_page_blocks("P0"),
                {"type": "image", "index": 2, "bbox": [0.10, 0.30, 0.90, 0.65], "content": []},
                _text_block(3, "Non-buggy nodes", bbox=[0.20, 0.40, 0.38, 0.43], line_count=1),
                _text_block(4, "Fig. 1 | Model output and", bbox=[0.06, 0.68, 0.49, 0.75], pitch=0.012, line_count=4),
                _text_block(5, "measured yields across groups.", bbox=[0.51, 0.68, 0.94, 0.75], pitch=0.012, line_count=4),
                # Counterexamples in body prose mentioning Figure 1 / Table 1 must stay TEXT
                _text_block(6, "Table 1 shows the diversity of", bbox=[0.08, 0.78, 0.48, 0.84], pitch=0.016, line_count=4),
                _text_block(7, "Figure 1 provides an overview", bbox=[0.52, 0.78, 0.92, 0.84], pitch=0.016, line_count=4),
            ],
        }
    ]
    rep = apply_stage1b_roles(pages, body_pitch=0.016)
    assert rep["visual_labels"] == ["0/3"]
    assert pages[0]["blocks"][3]["type"] == BlockType.TEXT
    assert pages[0]["blocks"][3]["_caption_fragment"] is True

    isolated_by_id = {r["id"]: r for r in rep["isolated"]}
    assert isolated_by_id["0/4"]["reason"] == "strict_caption_lead"
    assert isolated_by_id["0/5"]["reason"] == "strict_caption_continuation"
    assert pages[0]["blocks"][4]["type"] == BlockType.TEXT
    assert pages[0]["blocks"][4]["_stage1b_isolated"] is True
    assert pages[0]["blocks"][4]["_caption_fragment"] is True
    assert pages[0]["blocks"][5]["type"] == BlockType.TEXT
    assert pages[0]["blocks"][5]["_stage1b_isolated"] is True
    assert pages[0]["blocks"][5]["_caption_fragment"] is True
    assert rep["reclassified"] == []
    assert pages[0]["blocks"][6]["type"] == BlockType.TEXT
    assert pages[0]["blocks"][7]["type"] == BlockType.TEXT


def test_signal3_shaded_containers_restore_severed_body_link_and_skip_full_bg() -> None:
    pages = [
        [
            _text_block(0, "Anchor paragraph one.", bbox=[0.08, 0.14, 0.48, 0.22], pitch=0.016, line_count=4),
            _text_block(1, "Anchor paragraph two.", bbox=[0.52, 0.14, 0.92, 0.22], pitch=0.016, line_count=4),
            _text_block(2, "to inform clinical", bbox=[0.08, 0.70, 0.48, 0.88], pitch=0.016, line_count=4),
            _text_block(3, "RESEARCH IN CONTEXT panel text.", bbox=[0.54, 0.20, 0.92, 0.35], pitch=0.015, line_count=4),
            _text_block(4, "decision making at scale.", bbox=[0.52, 0.40, 0.92, 0.55], pitch=0.016, line_count=4),
        ],
        [
            _text_block(0, "RESEARCH ARTICLE", bbox=[0.06, 0.05, 0.28, 0.09], pitch=0.015, line_count=1),
            *_body_page_blocks("P1"),
        ],
        _body_page_blocks("P2"),
    ]
    model = ModelJson(
        pages=deepcopy(pages),
        page_index_map=[0, 1, 2],
        metadata={"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
    )
    page_containers = {
        0: [[0.52, 0.18, 0.94, 0.37], [0.0, 0.0, 1.0, 1.0]],  # panel + ignored full-page bg
        1: [[0.04, 0.03, 0.30, 0.11]],  # colored top banner
    }

    middle, report = project(model, resolver_mode="hybrid", page_containers=page_containers)
    reclassified = {r["id"]: r for r in report["stage1b_roles"]["reclassified"]}
    isolated = {r["id"]: r for r in report["stage1b_roles"]["isolated"]}
    assert isolated["0/3"] == {"id": "0/3", "reason": "shaded_container"}
    assert "0/3" not in reclassified
    assert middle.pages[0].blocks[3].type == BlockType.TEXT
    assert middle.pages[0].blocks[3].continues_prev is None
    assert middle.pages[0].blocks[3].continues_from is None
    assert reclassified["1/0"] == {"id": "1/0", "new_type": BlockType.HEADER, "reason": "shaded_container"}
    # Body shaded panel 0/3 stays preserved in text and Markdown while 0/4 bridges to 0/2 via Schema 2.0 continues_from.
    assert middle.pages[0].blocks[4].continues_prev is None
    assert middle.pages[0].blocks[4].continues_from == ContinuationTarget(page_idx=0, block_index=2)
    md = render_markdown(middle)
    assert "RESEARCH IN CONTEXT panel text." in md
    assert "to inform clinical decision making at scale." in md


def test_signal3_isolated_container_never_merges_into_preceding_body_text() -> None:
    pages = [
        [
            _text_block(0, "Anchor paragraph one.", bbox=[0.08, 0.14, 0.48, 0.22], pitch=0.016, line_count=4),
            _text_block(1, "Anchor paragraph two.", bbox=[0.52, 0.14, 0.92, 0.22], pitch=0.016, line_count=4),
            _text_block(2, "Main prose ends mid-sentence to inform", bbox=[0.08, 0.70, 0.48, 0.88], pitch=0.016, line_count=4),
            _text_block(3, "continued callout wording inside box", bbox=[0.54, 0.20, 0.92, 0.35], pitch=0.016, line_count=4),
        ],
        _body_page_blocks("P1"),
        _body_page_blocks("P2"),
    ]
    model = ModelJson(
        pages=deepcopy(pages),
        page_index_map=[0, 1, 2],
        metadata={"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
    )
    middle, report = project(model, resolver_mode="hybrid", page_containers={0: [[0.52, 0.18, 0.94, 0.37]]})
    assert [r["id"] for r in report["stage1b_roles"]["isolated"]] == ["0/3"]
    box_blk = middle.pages[0].blocks[3]
    assert box_blk.type == BlockType.TEXT
    assert box_blk.continues_prev is None
    assert box_blk.continues_from is None
    # Verify private _stage1b_isolated metadata was stripped before strict Schema 2.0 validation.
    assert "_stage1b_isolated" not in box_blk.model_dump(mode="python")


def test_extract_shaded_container_rects_filters_white_black_and_fullpage() -> None:
    path_infos = [
        SimpleNamespace(bbox=(0.0, 0.0, 600.0, 800.0), fill_visible=True, fill_rgba=(240, 240, 240, 255)),  # full page
        SimpleNamespace(bbox=(50.0, 50.0, 300.0, 200.0), fill_visible=True, fill_rgba=(255, 255, 255, 255)),  # white
        SimpleNamespace(bbox=(50.0, 220.0, 300.0, 260.0), fill_visible=True, fill_rgba=(0, 0, 0, 255)),  # solid black
        SimpleNamespace(bbox=(50.0, 300.0, 300.0, 420.0), fill_visible=False, fill_rgba=(200, 220, 240, 255)),  # invisible
        SimpleNamespace(bbox=(120.0, 160.0, 540.0, 340.0), fill_visible=True, fill_rgba=(245, 224, 220, 255)),  # shaded!
    ]
    fake_doc = SimpleNamespace(
        page_size=lambda _idx: (600.0, 800.0),
        get_page_path_infos=lambda _idx: path_infos,
    )
    rects = extract_shaded_container_rects(fake_doc, [1])
    assert list(rects) == [1]
    assert rects[1] == [[0.2, 0.2, 0.9, 0.425]]


def test_profile_short_slice_body_pitch_fallback() -> None:
    """Short (<3 page) slices compute body_pitch while >=3-page docs keep the 3-page quorum."""
    from docvortex.postprocess.hybrid.roles import _profile

    one_page = [{"page_idx": 0, "blocks": _body_page_blocks("P0")}]
    assert _profile(one_page)["body_pitch"] == 0.016

    two_pages_single_each = [
        {"page_idx": 0, "blocks": [_text_block(0, "P0 body.", bbox=[0.08, 0.14, 0.48, 0.22], pitch=0.016, line_count=4)]},
        {"page_idx": 1, "blocks": [_text_block(0, "P1 body.", bbox=[0.08, 0.14, 0.48, 0.22], pitch=0.018, line_count=4)]},
    ]
    assert _profile(two_pages_single_each)["body_pitch"] == 0.017

    three_pages_sparse = [
        {"page_idx": 0, "blocks": _body_page_blocks("P0")},
        {"page_idx": 1, "blocks": _body_page_blocks("P1")},
        {"page_idx": 2, "blocks": [_text_block(0, "Short.", bbox=[0.08, 0.14, 0.48, 0.16], pitch=0.016, line_count=1)]},
    ]
    assert _profile(three_pages_sparse)["body_pitch"] is None

