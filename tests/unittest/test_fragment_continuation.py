from copy import deepcopy
from io import BytesIO
from typing import Any
from zipfile import ZipFile

import pytest
from _span_test_utils import inline as spans
from docx import Document
from pypdf import PdfReader

from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.render import (
    PdfLayout,
    RenderMode,
    render_docx,
    render_epub,
    render_html,
    render_latex,
    render_markdown,
    render_pdf,
    render_structured_content,
)
from docvortex.render._internal.common.planner import build_render_plan
from docvortex.schema import MiddleJson, ModelJson

_METADATA = {"file_suffix": "pdf", "producer": {"name": "docvortex", "version": "test"}}


def _block(kind: str, index: int, box: list[float], text: str) -> dict[str, Any]:
    return {"type": kind, "index": index, "bbox": box, "content": spans(text)}


@pytest.mark.parametrize("panels", [1, 2])
def test_caption_round_trip_and_source_trace(panels: int) -> None:
    left = [0.06, 0.7, 0.49, 0.76]
    right = [0.51, 0.7, 0.94, 0.75]
    body = {"type": "chart_body", "content": "", "index": 0, "bbox": [0.06, 0.1, 0.94, 0.69], "image_path": "left.png"}
    chart = {"type": "chart", "index": 0, "bbox": body["bbox"], "content": [body]}
    first = _block("chart_caption", 1, left, "Fig. 1 | Extraction")
    first["content"][0]["styles"] = ["bold"]
    chart["content"].append(first)
    charts = [chart]
    if panels == 2:
        body["bbox"] = chart["bbox"] = [0.06, 0.1, 0.48, 0.69]
        box = [0.52, 0.1, 0.94, 0.69]
        charts.append(
            {"type": "chart", "index": 2, "bbox": box, "content": [dict(body, index=2, bbox=box, image_path="right.png")]}
        )
    tail = _block("chart_caption", 3, right, "and setup.")
    tail["continues_from"] = {"page_idx": 0, "block_index": 0, "child_index": 1}
    charts[-1]["content"].append(tail)
    doc = MiddleJson(pages=[{"page_idx": 0, "blocks": charts}], metadata=_METADATA, is_full_document=True)
    assert MiddleJson.from_json(doc.to_json()) == doc
    md = render_markdown(doc)
    assert "**Fig. 1 | Extraction** and setup." in md
    assert md.index("right.png" if panels == 2 else "left.png") < md.index("Fig. 1")
    plan = build_render_plan(doc, include_source_map=True)[0]
    refs = plan[-1].sources.children[-1].refs
    assert [ref.bbox for ref in refs] == [tuple(left), tuple(right)]
    assert [ref.block_index for ref in refs] == [0, 2 if panels == 2 else 0]
    html = render_html(doc, include_source_map=True)
    assert "data-docvortex-sources=" in html
    assert "and setup." in html
    blocks = render_structured_content(doc)["pages"][0]["blocks"]
    assert blocks[0]["captions"][0]["bbox"] == left
    assert blocks[-1]["captions"][-1]["continues_from"] == tail["continues_from"]
    assert doc.to_dict()["pages"][0]["blocks"] == charts


@pytest.mark.parametrize("case", ["continue", "full_stop", "marker", "gap", "different_column", "anchor"])
def test_page_notes_follow_their_own_reading_order(case: str) -> None:
    first = _block("page_footnote", 1, [0.1, 0.84, 0.9, 0.91], "1 The data were collected from")
    second = _block("page_footnote", 1, [0.1, 0.79, 0.9, 0.83], "three study sites.")
    if case == "full_stop":
        first["content"] = spans("1 Collection was completed.")
    elif case == "marker":
        second["content"] = spans("b) three study sites.")
    elif case == "different_column":
        second["bbox"] = [0.5, 0.79, 0.9, 0.83]
    elif case == "anchor":
        second["anchor"] = "note-2"
    model = ModelJson(
        metadata=_METADATA,
        page_index_map=[0, 2] if case == "gap" else [],
        pages=[
            [_block("text", 0, [0.1, 0.6, 0.9, 0.8], "Body paragraph"), first],
            [_block("text", 0, [0.1, 0.2, 0.9, 0.3], "continues here."), second],
        ],
    )
    doc = model_json_to_middle_json(model)
    tail = doc.pages[1].blocks[1]
    assert bool(tail.continues_from) == (case == "continue")
    if case == "continue":
        assert "1 The data were collected from three study sites." in render_markdown(doc)
        assert "1 The data were collected from three study sites." not in render_markdown(doc, mode=RenderMode.FULL)
        note = build_render_plan(doc, include_source_map=True)[0][1]
        assert [ref.page_idx for ref in note.sources.refs] == [0, 1]
    assert len(doc.pages[1].blocks) == 2


@pytest.mark.parametrize("invalid", ["missing", "forward", "wrong_role", "branch"])
def test_invalid_fragment_links_are_rejected(invalid: str) -> None:
    lead = _block("text", 0, [0.1, 0.1, 0.9, 0.2], "Lead")
    tail = _block("text", 1, [0.1, 0.2, 0.9, 0.3], "tail")
    tail["continues_from"] = {"page_idx": 0, "block_index": 0}
    blocks = [lead, tail]
    if invalid == "missing":
        tail["continues_from"]["block_index"] = 3
    elif invalid == "forward":
        tail["continues_from"]["block_index"] = 1
    elif invalid == "wrong_role":
        lead["type"] = "page_footnote"
    else:
        blocks.append(dict(deepcopy(tail), index=2))
    with pytest.raises(ValueError, match="continues_from"):
        MiddleJson(pages=[{"page_idx": 0, "blocks": blocks}], metadata=_METADATA, is_full_document=True)


def test_exported_notes_reflow_or_keep_physical_pages() -> None:
    first = _block("page_footnote", 0, [0.1, 0.84, 0.9, 0.91], "The notes include")
    second = _block("page_footnote", 0, [0.1, 0.79, 0.9, 0.83], "three study sites.")
    layout = {
        "version": 1,
        "pages": [{"page_idx": i, "width_pt": 612, "height_pt": 792} for i in range(2)],
    }
    doc = model_json_to_middle_json(
        ModelJson(metadata=_METADATA, page_index_map=[], pages=[[first], [second]], extensions={"docvortex_layout": layout})
    )
    original = doc.to_dict()
    combined = "The notes include three study sites."
    assert combined in render_latex(doc)
    assert any(paragraph.text == combined for paragraph in Document(BytesIO(render_docx(doc))).paragraphs)
    with ZipFile(BytesIO(render_epub(doc))) as book:
        assert any(combined in book.read(name).decode() for name in book.namelist() if name.endswith(".xhtml"))
    reflow = PdfReader(BytesIO(render_pdf(doc, layout=PdfLayout.REFLOW)))
    assert combined in reflow.pages[0].extract_text()
    physical = PdfReader(BytesIO(render_pdf(doc, layout=PdfLayout.ORIGINAL)))
    assert len(physical.pages) == 2
    assert "The notes include" in physical.pages[0].extract_text()
    assert "three study sites." in physical.pages[1].extract_text()
    assert doc.to_dict() == original


def test_numbered_caption_rejoins_a_split_proper_name() -> None:
    model = ModelJson(
        metadata=_METADATA,
        page_index_map=[],
        pages=[
            [
                {"type": "image", "bbox": [0.19, 0.06, 0.80, 0.43], "content": ""},
                _block("caption", 1, [0.08, 0.45, 0.49, 0.49], "Fig. 4 Radar chart comparing ExampleTool. Example-"),
                _block("caption", 2, [0.51, 0.45, 0.92, 0.48], "Tool occupies the outermost layer"),
            ]
        ],
    )
    doc = model_json_to_middle_json(model)
    caption = next(b for b in doc.pages[0].blocks if b.type == "image").content[-1]
    assert caption.content[0].content == "Tool occupies the outermost layer"
    assert caption.continues_from.child_index == 1
    assert "ExampleTool occupies the outermost layer" in render_markdown(doc)


@pytest.mark.parametrize("scenario", ["caption", "prose", "misaligned", "finished", "anchored", "one_column"])
def test_caption_under_aligned_panels_is_recovered_before_body_merge(scenario: str) -> None:
    support = [0.26, 0.067, 0.447, 0.184]
    if scenario == "misaligned":
        support[1] = 0.106
    if scenario == "one_column":
        support[0] = 0.34
    chart = {"type": "chart", "bbox": [0.46, 0.067, 0.739, 0.204], "content": ""}
    lead = _block("footnote", 2, [0.08, 0.213, 0.49, 0.267], "Fig. 6 Distribution of time. These are the two")
    tail = _block("text", 3, [0.508, 0.214, 0.918, 0.255], "most time-consuming stages.")
    if scenario == "prose":
        lead["content"] = spans("Note. Two stages are shown")
    if scenario == "finished":
        lead["content"] = spans("Fig. 6 Distribution of time.")
    if scenario == "anchored":
        tail["anchor"] = "separate"
    model = ModelJson(
        metadata=_METADATA,
        page_index_map=[],
        pages=[
            [_block("text", 0, [0.507, 0.365, 0.92, 0.62], "The report contains incomplete examples")],
            [
                dict(chart, bbox=support),
                chart,
                lead,
                tail,
                _block("text", 4, [0.079, 0.292, 0.489, 0.341], "(31%), requiring stronger validation."),
            ],
        ],
    )
    doc = model_json_to_middle_json(model)
    middle = doc.pages[1].blocks
    if scenario == "caption":
        owner = next(b for b in middle if b.type == "chart" and b.index == 1)
        fragments = owner.content[-2:]
        assert [b.type for b in fragments] == ["chart_caption", "chart_caption"]
        assert fragments[-1].continues_from.child_index == 1
        assert [b.bbox for b in fragments] == [tuple(lead["bbox"]), tuple(tail["bbox"])]
        assert not any(b.type == "text" and b.index == 3 for b in middle)
        assert "the two most time-consuming stages." in render_markdown(doc)
    else:
        assert any(b.type == "text" and b.index == 3 for b in middle)


@pytest.mark.parametrize(
    "tail,linked", [("Template Rendering). More details", True), ("Other details", False), ("Figure 3: Another chart", False)]
)
def test_caption_parenthesis_crosses_columns(tail: str, linked: bool) -> None:
    model = ModelJson(
        metadata=_METADATA,
        page_index_map=[],
        pages=[
            [
                {"type": "image", "bbox": [0.1, 0.1, 0.9, 0.7], "content": ""},
                _block("caption", 1, [0.08, 0.71, 0.49, 0.76], "Fig. 2 Pipeline (Stage 7:"),
                _block("caption", 2, [0.51, 0.71, 0.92, 0.76], tail),
            ]
        ],
    )
    doc = model_json_to_middle_json(model)
    assert bool(doc.pages[0].blocks[0].content[-1].continues_from) == linked
    if linked:
        assert "Stage 7: Template Rendering)" in render_markdown(doc)


@pytest.mark.parametrize("label,attached", [("Table 4: Ratings.", True), ("Table 4 shows ratings.", False)])
def test_side_table_legend(label: str, attached: bool) -> None:
    model = ModelJson(
        metadata=_METADATA,
        page_index_map=[],
        pages=[
            [
                {"type": "table", "bbox": [0.51, 0.36, 0.71, 0.46], "content": "<table><tr><td>A</td></tr></table>"},
                _block("text", 1, [0.72, 0.36, 0.88, 0.46], label),
            ]
        ],
    )
    doc = model_json_to_middle_json(model)
    blocks = doc.pages[0].blocks
    assert (len(blocks) == 1) == attached
    if attached:
        assert blocks[0].content[-1].type == "table_caption"


def test_page_footnote_continuation_allows_narrow_overflow_tail_and_skips_out_of_order_pages() -> None:
    from docvortex.postprocess.pdf_footnotes import link_page_footnotes

    first = _block("page_footnote", 1, [0.1, 0.84, 0.9, 0.91], "1 The data were collected from")
    narrow_tail = _block("page_footnote", 0, [0.1, 0.79, 0.35, 0.83], "three study sites.")
    pages = [{"page_idx": 0, "blocks": [deepcopy(first)]}, {"page_idx": 1, "blocks": [deepcopy(narrow_tail)]}]
    link_page_footnotes(pages)
    assert pages[1]["blocks"][0]["continues_from"] == {"page_idx": 0, "block_index": 1}

    reversed_pages = [{"page_idx": 1, "blocks": [deepcopy(narrow_tail)]}, {"page_idx": 0, "blocks": [deepcopy(first)]}]
    link_page_footnotes(reversed_pages)
    assert "continues_from" not in reversed_pages[0]["blocks"][0]

    missing_idx = _block("page_footnote", 0, [0.1, 0.84, 0.9, 0.91], "1 The data were collected from")
    missing_idx.pop("index")
    link_page_footnotes([{"page_idx": 0, "blocks": [missing_idx]}, {"page_idx": 1, "blocks": [deepcopy(narrow_tail)]}])
    assert "continues_from" not in narrow_tail
