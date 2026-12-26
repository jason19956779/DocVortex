"""Unit and roundtrip tests for DocVortex Hybrid deterministic refinements."""

from __future__ import annotations

import base64
from typing import Any

from docvortex.export import materialize_middle, validate_materialized_assets
from docvortex.postprocess.hybrid import apply_hybrid_refinements
from docvortex.schema import DocumentMetadata, MiddleJson, Producer

_TINY_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010101004800480000ffdb004300030202030202030303030403030405"
    "0805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f"
    "171816141812141514ffc0000b080001000101011100ffc400140001000000000000000000000000"
    "0000000009ffc4001410010000000000000000000000000000000000ffda0008010100003f00d2cf"
    "20ffd9"
)


class _FakeRenderResult:
    def __init__(self, data: bytes) -> None:
        self.data = data


class _FakeBbox:
    def __init__(self, vals: tuple[float, float, float, float]) -> None:
        self._vals = vals

    def __iter__(self):
        return iter(self._vals)


class _FakePage:
    def __init__(self, chars: list[dict[str, Any]], *, size: tuple[float, float] = (600.0, 800.0), rotation: int = 0) -> None:
        self._chars = chars
        self.size = size
        self.rotation = rotation

    def get_chars(self) -> list[dict[str, Any]]:
        return list(self._chars)


class _FakePDF:
    def __init__(
        self,
        page_count: int,
        chars_by_local: dict[int, list[dict[str, Any]]],
        *,
        forms_by_local: dict[int, list[tuple[float, float, float, float]]] | None = None,
        images_by_local: dict[int, list[tuple[float, float, float, float]]] | None = None,
    ) -> None:
        self.page_count = page_count
        self._chars = chars_by_local
        self._forms = forms_by_local or {}
        self._images = images_by_local or {}

    def __getitem__(self, idx: int) -> _FakePage:
        return _FakePage(self._chars.get(idx, []))

    def get_page_form_bboxes(self, idx: int) -> list[tuple[float, float, float, float]]:
        return list(self._forms.get(idx, []))

    def get_page_image_bboxes(self, idx: int) -> list[tuple[float, float, float, float]]:
        return list(self._images.get(idx, []))

    def render_image(self, _idx: int, **_kw: Any) -> _FakeRenderResult:
        return _FakeRenderResult(_TINY_JPEG)


def _chars_from_str(text: str, x0: float = 60.0, y0: float = 80.0, font: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, ch in enumerate(text):
        cx = x0 + i * 6.0
        entry: dict[str, Any] = {
            "char": ch,
            "bbox": _FakeBbox((cx, y0, cx + 5.0, y0 + 10.0)),
            "origin": (cx, y0 + 9.0),
            "rotation": 0.0,
            "writing_angle": 0.0,
            "text_render_mode": 0,
            "is_generated": False,
        }
        if font is not None:
            entry["font"] = dict(font)
        out.append(entry)
    return out


def test_apply_hybrid_refinements_prose_tables_and_idempotency() -> None:
    chars = [
        *_chars_from_str("19.4 (±7.1) AI Reviewer\u2019s Award ", x0=60.0, y0=80.0),
        *_chars_from_str(
            "FalseBold",
            x0=60.0,
            y0=160.0,
            font={"name": "Times-Roman", "weight": 695, "flags": 524292, "size": 10.0},
        ),
    ]
    # Note physical page_idx=4 maps to local_idx=0 (sliced page_range)
    doc = {
        "pages": [
            {
                "page_idx": 4,
                "blocks": [
                    {
                        "index": 0,
                        "type": "header",
                        "bbox": [0.05, 0.01, 0.9, 0.05],
                        "content": [{"type": "text", "content": "Line1\nLine2"}],
                    },
                    {
                        "index": 1,
                        "type": "table",
                        "bbox": [0.05, 0.05, 0.9, 0.16],
                        "content": [
                            {
                                "index": 1,
                                "type": "table_body",
                                "content": (
                                    "<table><tr><td>19.4 (<eq>\\pm</eq>.71)</td>"
                                    "<td>AI Reviewer&#x27;s Award</td></tr></table>"
                                ),
                            }
                        ],
                    },
                    {
                        "index": 2,
                        "type": "text",
                        "bbox": [0.05, 0.18, 0.5, 0.25],
                        "content": [{"type": "text", "content": "FalseBold\tword", "styles": ["bold"]}],
                    },
                    {
                        "index": 3,
                        "type": "text",
                        "bbox": [0.05, 0.30, 0.9, 0.35],
                        "content": [{"type": "equation_inline", "content": "F(1,10)=2.5, p<.001"}],
                    },
                ],
            }
        ],
        "extensions": {},
    }
    pdf = _FakePDF(page_count=1, chars_by_local={0: chars})
    report = apply_hybrid_refinements(doc, pdf_document=pdf, local_idx_by_page_idx={4: 0}, is_full_document=False)
    assert report["counts"]["header_newline_cleanup"] == 1
    assert report["counts"]["table_decimal_repair"] == 1
    assert report["counts"]["table_quote_sync"] == 1
    assert report["counts"]["tab_whitespace_cleanup"] == 1
    assert report["counts"]["false_bold_cleanup"] == 1
    assert report["counts"]["statistical_formatting"] == 1
    assert report["counts"]["reference_recovery"] == 0

    blocks = doc["pages"][0]["blocks"]
    assert blocks[0]["content"][0]["content"] == "Line1 Line2"
    assert "19.4 (<eq>\\pm</eq>7.1)" in blocks[1]["content"][0]["content"]
    assert "AI Reviewer\u2019s Award" in blocks[1]["content"][0]["content"]
    assert blocks[2]["content"][0]["content"] == "FalseBold word"
    assert blocks[2]["content"][0]["styles"] == []
    assert [s["content"] for s in blocks[3]["content"]] == ["F(1,10) = 2.5", ", ", "p < .001"]

    second = apply_hybrid_refinements(doc, pdf_document=pdf, local_idx_by_page_idx={4: 0}, is_full_document=False)
    assert not any(second["counts"].values())


def test_apply_hybrid_refinements_without_pdf_document() -> None:
    doc = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "index": 0,
                        "type": "header",
                        "bbox": [0.1, 0.01, 0.9, 0.05],
                        "content": [{"type": "text", "content": "A\nB"}],
                    },
                    {
                        "index": 1,
                        "type": "text",
                        "bbox": [0.1, 0.1, 0.9, 0.2],
                        "content": [{"type": "text", "content": "x\ty"}],
                    },
                ],
            }
        ],
        "extensions": {},
    }
    report = apply_hybrid_refinements(doc, pdf_document=None, is_full_document=False)
    assert report["counts"]["header_newline_cleanup"] == 1
    assert report["counts"]["tab_whitespace_cleanup"] == 1
    assert report["counts"]["table_decimal_repair"] == 0
    assert report["counts"]["false_bold_cleanup"] == 0


def test_gallery_grouping_materializes_and_validates_assets() -> None:
    data_uri = "data:image/jpeg;base64," + base64.b64encode(_TINY_JPEG).decode("ascii")
    form = (60.0, 80.0, 540.0, 320.0)
    panels = [
        (60.0, 80.0, 300.0, 200.0),
        (300.0, 80.0, 540.0, 200.0),
        (60.0, 200.0, 300.0, 320.0),
        (300.0, 200.0, 540.0, 320.0),
    ]
    blocks: list[dict[str, Any]] = [
        {
            "index": i,
            "type": "image",
            "bbox": [p[0] / 600.0, p[1] / 800.0, p[2] / 600.0, p[3] / 800.0],
            "content": [
                {
                    "index": i,
                    "type": "image_body",
                    "bbox": [p[0] / 600.0, p[1] / 800.0, p[2] / 600.0, p[3] / 800.0],
                    "content": "",
                    "image_base64": data_uri,
                }
            ],
        }
        for i, p in enumerate(panels)
    ]
    blocks.append(
        {
            "index": 4,
            "type": "text",
            "bbox": [0.1, 0.405, 0.9, 0.43],
            "content": [{"type": "text", "content": "Figure 1: Sample grid."}],
        }
    )
    meta = DocumentMetadata(file_suffix="pdf", producer=Producer(name="docvortex", version="0.8.6+mineru.11"))
    doc = {
        "schema": "docvortex.middle",
        "metadata": meta.model_dump(mode="json", by_alias=True, exclude_none=True),
        "is_full_document": True,
        "pages": [{"page_idx": 0, "blocks": blocks}],
        "extensions": {},
    }
    pdf = _FakePDF(page_count=1, chars_by_local={0: []}, forms_by_local={0: [form]}, images_by_local={0: panels})
    report = apply_hybrid_refinements(doc, pdf_document=pdf, local_idx_by_page_idx={0: 0}, is_full_document=True)
    assert report["counts"]["geometry_repairs"] == 1
    assert len(doc["pages"][0]["blocks"]) == 1
    mj = MiddleJson.model_validate(doc)
    mat_mj, assets = materialize_middle(mj)
    payloads = dict(assets.items())
    validate_materialized_assets(mat_mj, payloads)
    assert len(payloads) == 1
    key = next(iter(payloads))
    assert mat_mj.extensions["docvortex_asset_manifest"]["assets"][key]["kind"] == "pdf_crop"
    assert mat_mj.extensions["docvortex_asset_manifest"]["assets"][key]["dpi"] == 320


def test_statistical_prob_effect_separator_normalization_and_counterexamples() -> None:
    from docvortex.postprocess.hybrid.refinement import apply_statistical_clause_formatting

    pages = [
        {
            "page_idx": 3,
            "blocks": [
                {
                    "index": 11,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "p < .05"},
                        {"type": "text", "content": " ", "styles": []},
                        {"type": "equation_inline", "content": "\\eta^2 = .08"},
                    ],
                },
                {
                    "index": 12,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "p < .05"},
                        {"type": "text", "content": ". ", "styles": []},
                        {"type": "equation_inline", "content": "\\eta^2 = .08"},
                    ],
                },
                {
                    "index": 13,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "ps < .05"},
                        {"type": "text", "content": ". A significant Size effect", "styles": []},
                    ],
                },
                {
                    "index": 14,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "p = .035"},
                        {"type": "text", "content": ", partial ", "styles": []},
                        {"type": "equation_inline", "content": "\\eta^2 = .071"},
                    ],
                },
                {
                    "index": 15,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "p = .041"},
                        {"type": "text", "content": "; partial ", "styles": []},
                        {"type": "equation_inline", "content": "\\eta^2 = .071"},
                    ],
                },
                {
                    "index": 16,
                    "type": "text",
                    "content": [
                        {"type": "equation_inline", "content": "p < .05"},
                        {"type": "text", "content": ". ", "styles": ["italic"]},
                        {"type": "equation_inline", "content": "\\eta^2 = .08"},
                    ],
                },
            ],
        }
    ]
    events = apply_statistical_clause_formatting(pages)
    assert len(events) == 2
    assert {e["index"] for e in events} == {11, 12}
    assert pages[0]["blocks"][0]["content"][1] == {"type": "text", "content": ", ", "styles": []}
    assert pages[0]["blocks"][1]["content"][1] == {"type": "text", "content": ", ", "styles": []}
    assert pages[0]["blocks"][2]["content"][1]["content"] == ". A significant Size effect"
    assert pages[0]["blocks"][3]["content"][1]["content"] == ", partial "
    assert pages[0]["blocks"][4]["content"][1]["content"] == "; partial "
    assert pages[0]["blocks"][5]["content"][1] == {"type": "text", "content": ". ", "styles": ["italic"]}
    assert apply_statistical_clause_formatting(pages) == []
