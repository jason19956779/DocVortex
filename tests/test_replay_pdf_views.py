from copy import deepcopy
from typing import Any

import pytest

from tools.replay_pdf_views import replay

Block = dict[str, Any]


def text(index: int, top: float, value: str) -> Block:
    return {
        "type": "text",
        "index": index,
        "bbox": [0.1, top, 0.5, top + 0.04],
        "lines": [{"bbox": [0.1, y, 0.5, y + 0.018]} for y in (top, top + 0.02)],
        "content": [{"type": "text", "content": value}],
    }


def pair() -> list[Block]:
    return [{"page_idx": 0, "blocks": [text(1, 0.8, "we measured")]}, {"page_idx": 1, "blocks": [text(3, 0.1, "the results.")]}]


def test_view_keeps_source_and_traces_notes() -> None:
    raw = pair()
    raw[0]["blocks"].append({"index": 4, "type": "page_footnote"})
    raw[1]["blocks"].insert(0, {"index": 2, "type": "header"})
    original = deepcopy(raw)
    report = replay(raw)
    assert raw == original
    assert replay(raw) == report
    assert report["current"] == report["filtered"]
    assert report["filtered"]["1/3"]["join"] == "0/1"
    assert report["filtered"]["1/3"]["context"] == [{"id": "0/4", "skip": "page_footnote"}, {"id": "1/2", "skip": "header"}]


@pytest.mark.parametrize("role", ["paragraph_title", "equation", "unknown", "code"])
def test_barrier(role: str) -> None:
    raw = pair()
    raw[0]["blocks"].append({"index": 2, "type": role})
    result = replay(raw)
    assert result["filtered"]["1/3"]["join"] is None
    assert result["changed_links"] == (["1/3"] if role == "code" else [])


def test_list_tail_has_a_child_address() -> None:
    raw = pair()
    raw[0]["blocks"] = [{"type": "list", "sub_type": "text", "index": 4, "content": raw[0]["blocks"]}]
    report = replay(raw)
    assert report["filtered"]["1/3"]["join"] == "0/4/0"
    assert report["current"] == report["filtered"]


def test_anchor() -> None:
    raw = pair()
    raw[1]["blocks"][0]["anchor"] = "section"
    result = replay(raw)
    assert result["changed_links"] == ["1/3"]
    assert result["filtered"]["1/3"]["reason"] == "anchor"


def test_original_page_numbers_and_complete_plate() -> None:
    raw = pair()
    raw[1]["page_idx"] = 2
    assert replay(raw)["filtered"]["2/3"]["reason"] == "page_gap"
    caption = {**text(1, 0.8, "Fig. 1 | Example"), "type": "image_caption"}
    visual = {"index": 0, "type": "image", "content": [{"type": "image_body", "index": 0}, caption]}
    raw.insert(1, {"page_idx": 1, "blocks": [visual]})
    assert replay(raw)["filtered"]["2/3"]["join"] == "0/1"
    raw[1]["blocks"].append({"type": "paragraph_title", "index": 2})
    assert replay(raw)["filtered"]["2/3"]["join"] is None


def test_side_caption_can_steal_body_link() -> None:
    raw = pair()
    table = {"index": 0, "type": "table", "bbox": [0.1, 0.1, 0.5, 0.14], "content": [{"type": "table_body", "index": 0}]}
    note = {**text(1, 0.1, "Table 4: Scores."), "bbox": [0.51, 0.1, 0.85, 0.14]}
    raw[1]["blocks"][:0] = [table, note]
    result = replay(raw)
    (trial,) = result["ownership_trials"]
    assert trial["source"] == "1/1" and trial["owner"] == "1/0"
    assert trial["effects"][0]["as_caption"]["join"] == "0/1"
    assert trial["effects"][0]["as_body"]["join"] is None
    note["content"][0]["content"] = "Table 4 shows the results."
    assert not replay(raw)["ownership_trials"]


def test_reject_unordered_or_finalized_input() -> None:
    raw = pair()
    with pytest.raises(ValueError, match="increasing"):
        replay(raw[::-1])
    for page in raw:
        page["blocks"][0].pop("lines")
    with pytest.raises(ValueError, match="line evidence"):
        replay(raw)
