from copy import deepcopy

import pytest

from tools.replay_pdf_roles import Block, _decide, _profile, _project, compare


def _text(index: int, value: str, x: float, pitch: float = 0.012) -> Block:
    return {
        "index": index,
        "type": "text",
        "bbox": [x, 0.71, x + 0.39, 0.78],
        "content": [{"type": "text", "content": value, "styles": ["bold"] if index == 2 else []}],
        "lines": [{"bbox": [x, 0.71 + i * pitch, x + 0.39, 0.72 + i * pitch]} for i in range(4)],
    }


def _plate() -> Block:
    return {
        "page_idx": 4,
        "blocks": [
            {
                "index": 0,
                "type": "image",
                "bbox": [0.08, 0.1, 0.92, 0.70],
                "content": [
                    {
                        "index": 0,
                        "type": "image_body",
                        "content": "",
                        "image_path": "figure.png",
                        "bbox": [0.08, 0.1, 0.92, 0.70],
                    }
                ],
            },
            {**_text(1, "Panel B", 0.12), "bbox": [0.12, 0.2, 0.43, 0.23], "lines": [{"bbox": [0.12, 0.2, 0.43, 0.23]}]},
            _text(2, "Fig. 1 | Model output and", 0.1),
            _text(3, "the final results.", 0.51),
        ],
    }


def test_new_pair_keeps_enclosed_text_and_geometry() -> None:
    pages = [
        {"page_idx": i, "blocks": [_text(0, "First paragraph.", 0.1, 0.016), _text(1, "Second paragraph.", 0.51, 0.016)]}
        for i in range(3)
    ]
    pages.append(_plate())
    original = deepcopy(pages)
    roles = compare(pages)["roles"]
    assert pages == original
    (chain,) = roles["chains"]
    assert chain["sources"] == ["4/2", "4/3"]
    assert chain["links"] == [None, {"page_idx": 4, "block_index": 0, "child_index": 1}]
    assert chain["boxes"] == [b["bbox"] for b in pages[-1]["blocks"][2:]]
    assert "4/1" in roles["body"]
    assert roles["inventory"]["4/1"]["role"] == "text"
    assert _profile(pages[:2])["body_pitch"] == 0.016
    assert _profile([*pages[:2], {"page_idx": 2, "blocks": []}])["body_pitch"] is None


@pytest.mark.parametrize(
    "case",
    [
        "anchor",
        "second_label",
        "empty",
        "sentence",
        "body_pitch",
        "unknown_pitch",
        "heading",
        "missing_asset",
        "unrelated",
        "bad_lines",
        "weak",
        "no_style",
        "explicit",
    ],
)
def test_protect_independent_body(case: str) -> None:
    page = _plate()
    visual, middle, left, right = page["blocks"]
    pitch = 0.016
    if case == "anchor":
        right["anchor"] = "section"
    elif case == "second_label":
        right["content"][0]["content"] = "Figure 2: Another result"
    elif case == "empty":
        right["content"] = []
    elif case == "sentence":
        left["content"][0]["content"] = "Fig. 1 | Completed."
    elif case == "body_pitch":
        pitch = 0.012
    elif case == "unknown_pitch":
        pitch = None
    elif case == "heading":
        middle.update(type="paragraph_title", bbox=[0.08, 0.70, 0.7, 0.71])
    elif case == "missing_asset":
        del visual["content"][0]["image_path"]
    elif case == "unrelated":
        visual["bbox"][2] = 0.5
    elif case == "bad_lines":
        right["lines"] = []
    elif case == "weak":
        left["content"][0]["content"] = "Fig. 1 | Complete phrase"
    elif case == "no_style":
        left["content"][0]["styles"] = []
    elif case == "explicit":
        right["continues_from"] = {"page_idx": 4, "block_index": 1}
    assert not _project(page, _decide(page, pitch))
    assert len(page["blocks"]) == 4


def test_side_caption_tie_keeps_source() -> None:
    left = {"index": 0, "type": "table", "bbox": [0.01, 0.71, 0.39, 0.78], "content": [{"type": "table_body"}]}
    right = {**left, "index": 2, "bbox": [0.61, 0.71, 0.99, 0.78]}
    note = {**_text(1, "Table 1: Measurements", 0.4), "bbox": [0.4, 0.71, 0.6, 0.78]}
    page = {"page_idx": 0, "blocks": [left, note, right]}
    decisions = _decide(page, None)
    assert decisions[0]["status"] == "ambiguous"
    assert not _project(page, decisions)
    assert page["blocks"][1]["type"] == "text"
    assert page["blocks"][1]["_caption_fragment"]


def test_no_table_capture_of_reference() -> None:
    table = {"index": 1, "type": "table", "bbox": [0.52, 0.71, 0.99, 0.78], "content": [{"type": "table_body"}]}
    note = _text(0, "Table 4 shows the results.", 0.12)
    page = {"page_idx": 0, "blocks": [note, table]}
    assert _decide(page, None)[0]["status"] == "retain"
    note["content"][0]["content"] = "Table 4: Summary"
    assert _decide(page, None)[0]["status"] == "caption"


def test_unnumbered_prose_cannot_replace_a_figure_note() -> None:
    visual, _, left, right = _plate()["blocks"]
    left.update(type="image_footnote")
    visual["content"].append(left)
    page = {"page_idx": 0, "blocks": [visual, right]}
    for value in ("General note", "Fig. 6 illustrates our", "Fig. 6 Results.", "Table 6: Results and"):
        left["content"][0]["content"] = value
        assert _decide(page, 0.016)[0]["status"] == "retain"
    left["content"][0]["content"] = "Fig. 6 Distribution of time across"
    assert _decide(page, 0.016)[0]["status"] == "caption"
    assert _decide(page, 0.012)[0]["status"] == "retain"
