"""Exercise the actual ModelJson to MiddleJson boundary of the integrated replay."""

from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.schema import ModelJson
from tests.test_replay_pdf_roles import _plate, _text
from tools.replay_pdf_integrated import project


def _fixture(count: int) -> ModelJson:
    blocks = _plate()["blocks"]
    blocks[0] = {**blocks[0]["content"][0], "type": "image"}
    pages = [[_text(0, "First paragraph.", 0.1, 0.016), _text(1, "Second paragraph.", 0.51, 0.016)] for _ in range(count)]
    return ModelJson(
        pages=[*pages, blocks],
        page_index_map=[*range(count), 4],
        metadata={"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
    )


def test_project_preserves_boxes_and_source() -> None:
    model = _fixture(3)
    before = model.to_dict()
    middle, report = project(model)
    assert model.to_dict() == before
    (chain,) = report["chains"]
    visual, enclosed = middle.to_dict()["pages"][-1]["blocks"]
    assert enclosed["type"] == "text"
    _, first, second = visual["content"]
    assert first["type"] == second["type"] == "image_caption"
    assert [first["bbox"], second["bbox"]] == chain["boxes"]
    assert second["continues_from"] == {"page_idx": 4, "block_index": 0, "child_index": 1}


def test_insufficient_profile_keeps_baseline() -> None:
    model = _fixture(2)
    middle, report = project(model)
    assert not report["chains"]
    assert middle == model_json_to_middle_json(model)


def test_project_reports_paragraph_links_and_respects_disabled_mode() -> None:
    pages = [
        [_text(0, "GPT-2 (Radford et al.", 0.1, 0.016)],
        [_text(0, "2019) first demonstrated.", 0.1, 0.016), _text(1, "Second paragraph.", 0.51, 0.016)],
    ]
    model = ModelJson(
        pages=pages,
        page_index_map=[0, 1],
        metadata={"file_suffix": "pdf", "producer": {"name": "test", "version": "1"}},
    )
    middle, report = project(model, resolver_mode="disabled")
    assert "paragraph_links" in report
    assert report["paragraph_links"]["mode"] == "disabled"
    assert not middle.pages[1].blocks[0].continues_prev
