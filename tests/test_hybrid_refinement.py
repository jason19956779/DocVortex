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


def test_repair_table_decimals_rejects_ambiguous_leading_zero_10x_shift() -> None:
    """Missing leading zero (±.25 for ±0.25) must not rewrite to ±2.5 when another row has ±2.5."""
    from docvortex.postprocess.hybrid.refinement import repair_table_decimals

    chars = _chars_from_str("10.0 (±0.25) 10.0 (±2.5)", x0=60.0, y0=80.0)
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "index": 0,
                    "type": "table",
                    "bbox": [0.05, 0.05, 0.9, 0.2],
                    "content": [
                        {
                            "index": 0,
                            "type": "table_body",
                            "content": (
                                "<table><tr><td>10.0 (<eq>\\pm</eq>.25)</td>"
                                "<td>10.0 (<eq>\\pm</eq>2.5)</td></tr></table>"
                            ),
                        }
                    ],
                }
            ],
        }
    ]
    pdf = _FakePDF(page_count=1, chars_by_local={0: chars})
    assert repair_table_decimals(pages, pdf, local_idx_by_page_idx={0: 0}) == []
    assert "(.25)" not in pages[0]["blocks"][0]["content"][0]["content"]
    assert "<eq>\\pm</eq>.25)" in pages[0]["blocks"][0]["content"][0]["content"]


def test_sync_table_apostrophes_preserves_html_attributes_and_eq_primes() -> None:
    """HTML tags/URLs and <eq> primes remain untouched while plain text syncs apostrophe glyph."""
    from docvortex.postprocess.hybrid.refinement import sync_table_apostrophes

    chars = _chars_from_str("Reviewer\u2019s ", x0=60.0, y0=80.0)
    raw = (
        '<table><tr><td><a href="https://example.com/O\'Reilly">O\'Reilly</a> '
        "<eq>A'B</eq> Reviewer&#x27;s</td></tr></table>"
    )
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "index": 0,
                    "type": "table",
                    "bbox": [0.05, 0.05, 0.9, 0.2],
                    "content": [{"index": 0, "type": "table_body", "content": raw}],
                }
            ],
        }
    ]
    pdf = _FakePDF(page_count=1, chars_by_local={0: chars})
    events = sync_table_apostrophes(pages, pdf, local_idx_by_page_idx={0: 0})
    out = pages[0]["blocks"][0]["content"][0]["content"]
    assert len(events) == 1
    assert 'href="https://example.com/O\'Reilly"' in out
    assert "<eq>A'B</eq>" in out
    assert "Reviewer\u2019s" in out


def test_gallery_preserves_trailing_footer_and_page_number() -> None:
    """Gallery grouping keeps trailing footer and page_number blocks below the plate."""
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
    blocks.extend(
        [
            {
                "index": 4,
                "type": "text",
                "bbox": [0.1, 0.405, 0.9, 0.43],
                "content": [{"type": "text", "content": "Figure 1: Sample grid."}],
            },
            {
                "index": 5,
                "type": "footer",
                "bbox": [0.1, 0.92, 0.7, 0.95],
                "content": [{"type": "text", "content": "Running footer"}],
            },
            {
                "index": 6,
                "type": "page_number",
                "bbox": [0.85, 0.92, 0.92, 0.95],
                "content": [{"type": "text", "content": "21"}],
            },
        ]
    )
    meta = DocumentMetadata(file_suffix="pdf", producer=Producer(name="docvortex", version="0.8.6+mineru.12"))
    doc = {
        "schema": "docvortex.middle",
        "metadata": meta.model_dump(mode="json", by_alias=True, exclude_none=True),
        "is_full_document": True,
        "pages": [{"page_idx": 0, "blocks": blocks}],
        "extensions": {},
    }
    pdf = _FakePDF(page_count=1, chars_by_local={0: []}, forms_by_local={0: [form]}, images_by_local={0: panels})
    apply_hybrid_refinements(doc, pdf_document=pdf, local_idx_by_page_idx={0: 0}, is_full_document=True)
    types = [b["type"] for b in doc["pages"][0]["blocks"]]
    assert types == ["image", "footer", "page_number"]


def test_repair_marks_places_closing_paren_outside_equation_and_renders_adjacent_math() -> None:
    """Missing ')' from outer prose is appended to text span, and adjacent $eq$ spans separate."""
    from docvortex.options import LatexDelimitersConfig
    from docvortex.postprocess.hybrid.refinement import _repair_marks
    from docvortex.render._internal.markdown.inline import render_inline_spans
    from docvortex.schema import EquationInlineSpan

    block = {
        "content": [
            {"type": "text", "content": "(mean = "},
            {"type": "equation_inline", "content": "1.23"},
            {"type": "text", "content": "show effect"},
        ]
    }
    lines = [_chars_from_str("(mean = 1.23)show effect")]
    assert _repair_marks(block, lines, None) == ["closing parenthesis"]
    assert block["content"][1]["content"] == "1.23"
    assert block["content"][2]["content"] == ")show effect"
    assert _repair_marks(block, lines, None) == []

    delimiters = LatexDelimitersConfig.model_validate({"inline": {"left": "$", "right": "$"}})
    rendered = render_inline_spans(
        [EquationInlineSpan(type="equation_inline", content="a"), EquationInlineSpan(type="equation_inline", content="b")],
        delimiters,
    )
    assert rendered == "$a$ $b$"


def test_planner_preserves_three_block_continues_from_chain() -> None:
    """A --(continues_from over box)--> B --(continues_prev)--> C merges A+B+C without touching box."""
    from docvortex.render import RenderMode, render_markdown
    from docvortex.schema import ContinuationTarget, PageInfo, TextBlock

    meta = DocumentMetadata(file_suffix="pdf", producer=Producer(name="docvortex", version="0.8.6+mineru.12"))
    middle = MiddleJson(
        metadata=meta,
        is_full_document=True,
        pages=[
            PageInfo(
                page_idx=0,
                blocks=[
                    TextBlock(
                        type="text",
                        index=0,
                        bbox=(0.1, 0.1, 0.5, 0.2),
                        content=[{"type": "text", "content": "Part A"}],
                    ),
                    TextBlock(
                        type="text",
                        index=1,
                        bbox=(0.55, 0.1, 0.9, 0.2),
                        content=[{"type": "text", "content": "CALLOUT"}],
                    ),
                    TextBlock(
                        type="text",
                        index=2,
                        bbox=(0.1, 0.3, 0.5, 0.4),
                        content=[{"type": "text", "content": "Part B"}],
                        continues_from=ContinuationTarget(page_idx=0, block_index=0),
                    ),
                    TextBlock(
                        type="text",
                        index=3,
                        bbox=(0.1, 0.5, 0.5, 0.6),
                        content=[{"type": "text", "content": "Part C"}],
                        continues_prev=True,
                    ),
                ],
            )
        ],
        extensions={},
    )
    md = render_markdown(middle, mode=RenderMode.DEFAULT)
    assert "Part A Part B Part C" in md
    assert "CALLOUT" in md
    assert "CALLOUT Part C" not in md


def test_recover_trailing_references_and_abstentions() -> None:
    """Ported from experiment.hybrid_v2 reference trial: recover once and abstain on counterexamples."""
    from copy import deepcopy

    import pytest

    from docvortex.postprocess.hybrid.refinement import _plain, recover_trailing_references

    def _sample() -> list[dict[str, Any]]:
        def _block(i: int, y: float, text: str, role: str = "header") -> dict[str, Any]:
            return {"index": i, "type": role, "bbox": [0.1, y, 0.5, y + 0.05], "content": [{"type": "text", "content": text}]}

        prev = [_block(i, 0.74 + 0.06 * i, "Author, A. (2019). A study on the effects of", "ref_text") for i in range(3)]
        last = [_block(0, 0.01, "Journal of Science"), _block(1, 0.07, "sunlight. Science, 42, 1\u20135.")]
        last.extend(
            _block(i, 0.13 + (i - 2) * 0.06, f"Author, B. ({2010 + i}). A controlled study of exposure.") for i in range(2, 5)
        )
        last.append(_block(5, 0.31, "Acknowledgments: We thank everyone involved in this study."))
        return [{"page_idx": 3, "blocks": prev}, {"page_idx": 4, "blocks": last}]

    pages = _sample()
    blocks = pages[1]["blocks"]
    before = [_plain(b) for b in blocks]
    assert [c["index"] for c in recover_trailing_references(pages)] == [1, 2, 3, 4, 5]
    assert [b["type"] for b in blocks] == ["header"] + ["ref_text"] * 4 + ["text"]
    assert blocks[1]["continues_prev"]
    assert [_plain(b) for b in blocks] == before
    assert not recover_trailing_references(pages)

    for case in ("blank", "header", "mixed", "gap", "short", "overlap", "repeated", "no_context", "no_geometry"):
        cand = _sample()
        cblocks = cand[-1]["blocks"]
        if case == "blank":
            cblocks.clear()
        elif case == "header":
            del cblocks[1:]
        elif case == "mixed":
            cblocks[0]["type"] = "text"
        elif case == "gap":
            cand[1]["page_idx"] += 1
        elif case == "short":
            del cblocks[4]
        elif case == "overlap":
            cblocks[3]["bbox"] = cblocks[2]["bbox"]
        elif case == "repeated":
            cand[0]["blocks"].append(deepcopy(cblocks[2]))
        elif case == "no_geometry":
            del cblocks[3]["bbox"]
        else:
            cand[0]["blocks"][-1]["type"] = "text"
        original = deepcopy(cand)
        assert recover_trailing_references(cand) == []
        assert cand == original

    completed = _sample()
    completed[0]["blocks"][-1]["content"][0]["content"] += "."
    assert [c["index"] for c in recover_trailing_references(completed)] == [2, 3, 4, 5]
    assert completed[1]["blocks"][1]["type"] == "header"
    _ = pytest


def test_source_repairs_column_authors_marks_and_gallery_counterexamples() -> None:
    """Ported from experiment.hybrid_v2 source_repairs trial against DocVortex refinement helpers."""
    from docvortex.postprocess.hybrid.refinement import (
        _gallery,
        _join_authors,
        _repair_marks,
        _restore_column,
        _visible_in,
    )

    def _glyphs(text: str, x: int = 0, y: int = 0) -> list[dict[str, Any]]:
        return [
            {"char": c, "bbox": (x + i * 5, y, x + i * 5 + 5, y + 8), "origin": (x + i * 5, y + 8)}
            for i, c in enumerate(text)
        ]

    def _blk(text: str, index: int = 0) -> dict[str, Any]:
        return {"type": "text", "content": [{"type": "text", "content": text}], "index": index, "bbox": (0.1, 0.1, 0.3, 0.12)}

    # _restore_column with blank labels and counterexamples
    rows: list[str] = []
    chars: list[dict[str, Any]] = []
    box = (0, 0, 250, 90)
    for y, first in enumerate(("Group", "Cat", "", "Dog", "", "Fish")):
        second, a, b = ("Item", "N", "Rate") if not y else ("Name", "10", "3.40")
        label = (first + " " + second).strip()
        rows.append(f"<tr><td>{label}</td><td>{a}</td><td>{b}</td></tr>")
        for value, x in ((first, 0), (second, 60), (a, 110), (b, 160)):
            chars.extend(_glyphs(value, x, y * 12))
    table = "<table><tbody>" + "".join(rows) + "</tbody></table>"
    rebuilt = _restore_column(table, chars, box)
    assert "<td>Group</td><td>Item</td>" in rebuilt
    assert rebuilt.count("<td></td><td>Name</td><td>10</td><td>3.40</td>") == 2
    for other in (rebuilt, table.replace("<td>", '<td rowspan="2">', 1), table.replace("10", "11", 1)):
        assert _restore_column(other, chars, box) == other
    chars[-1]["rotation"] = 90
    assert _restore_column(table, chars, box) == table
    assert _visible_in(chars, box)[-1]["rotation"] == 90

    # _join_authors requires context, repetition, and proximity
    context = [_blk("Doe, C. 1999 Prior work") for _ in range(3)]
    pairs: list[dict[str, Any]] = []
    for i in range(3):
        item = _blk("2001 More than twenty characters in this title", 2 * i + 1)
        item["bbox"] = (0.1 if i < 2 else 0.6, 0.121, 0.43, 0.2)
        pairs.extend([_blk("Lin, L.", 2 * i), item])
    assert _join_authors(pairs) == []
    assert _join_authors(context + pairs[:2]) == []
    assert _join_authors(context + pairs) == [1, 3]
    assert _join_authors(context + pairs) == []

    # _repair_marks rejects ambiguous/unrelated decimals and verifies matching close paren
    b_dec = {"content": [{"type": "equation_inline", "content": "T = 2.34."}]}
    follow = {"type": "text", "continues_prev": True, "content": [{"type": "equation_inline", "content": "p < .01"}]}
    for s in ("2.34.", "12.34,", "2.342.34,", ""):
        assert _repair_marks(b_dec, [_glyphs(s)], follow) == []
    assert _repair_marks(b_dec, [_glyphs("2.34,")], None) == []
    assert _repair_marks(b_dec, [_glyphs("2.34,")], follow) == ["terminal comma"]
    assert [v["content"] for v in b_dec["content"]] == ["T = 2.34", ","]

    b_par = {
        "content": [
            *_blk("Subjects (")["content"],
            {"type": "equation_inline", "content": "n=3.2"},
            *_blk(" entered")["content"],
        ]
    }
    assert _repair_marks(b_par, [_glyphs("3.2)other")], None) == []
    assert _repair_marks(b_par, [_glyphs("3.2)entered")], None) == ["closing parenthesis"]
    assert _repair_marks(b_par, [_glyphs("3.2)entered")], None) == []

    # _gallery rejects overlaps and unaccounted text
    form = (0.1, 0.1, 0.9, 0.5)
    panels = [(x, y, r, bt) for x, r in ((0.1, 0.5), (0.5, 0.9)) for y, bt in ((0.1, 0.3), (0.3, 0.5))]
    gblocks: list[dict[str, Any]] = [{"type": "image", "bbox": p, "content": [{"type": "image_body"}]} for p in panels[:2]]
    caption = {**_blk("Figure 7. Example"), "bbox": (0.1, 0.51, 0.9, 0.55)}
    gblocks.append(caption)
    assert _gallery(gblocks, [form], panels) == [(form, caption)]
    assert not _gallery(gblocks, [form], panels + panels[:1])
    assert not _gallery(gblocks + [_blk("Keep this")], [form], panels)
    assert not _gallery(gblocks[:-1], [form], panels)


def test_operator_macros_assignment_rows_decimal_unit_and_stat_clauses() -> None:
    """Ported from experiment.hybrid_v2 operator, assignment, decimal, and stat span counterexamples."""
    from docvortex.postprocess.hybrid.refinement import (
        _assignment_row_spans,
        _contiguous_decimal_unit,
        _format_operator_call,
        _stat_clauses,
    )

    # Operator macro formatting requires exact unambiguous native call
    val = r"A = \mathrm{SUM} (x)"
    expected = r"A = \operatorname{SUM} (x)"
    assert _format_operator_call(val, "A = SUM(x)") == expected
    for src in ("", "A = SUM", "A = SUM(x) + SUM(y)", "A = OTHER(x)"):
        assert _format_operator_call(val, src) == val
    assert _format_operator_call(expected, "A = SUM(x)") == expected
    assert _format_operator_call(r"A = \text{as written} (x)", "as written(x)") == r"A = \text{as written} (x)"
    assert _format_operator_call(r"a\}} \text {Rank-2} (x)", "}Rank-2(x)") == r"a\}} \operatorname{Rank-2} (x)"

    # Dual-index assignment rows and mismatch abstention
    def _native_scripts(text: str) -> list[dict[str, Any]]:
        result = []
        for i, c in enumerate(text):
            prev = text[i - 1] if i else ""
            x = 5 * i - 5 * int(c == "\U0001d439")
            shift = 3 if c == "\U0001d439" else -3 if prev == "\U0001d443" else 0
            result.append(
                {
                    "origin": (x, 20 + shift),
                    "char": c,
                    "font": {"size": 7 if shift else 10},
                    "bbox": [x, 12 + shift, x + 5, 22 + shift],
                }
            )
        return result

    def _spans() -> list[dict[str, Any]]:
        return [
            {"type": "text", "styles": [], "content": "See \U0001d4432\U0001d439 = 4, \U0001d443"},
            {"type": "text", "styles": ["superscript"], "content": "3"},
            {"type": "text", "styles": [], "content": "\U0001d439 = 5, and "},
            {"type": "equation_inline", "content": "P_{F}^{5}=9."},
        ]

    chars = _native_scripts("\U0001d4432\U0001d439=4,\U0001d4433\U0001d439=5,and\U0001d4435\U0001d439=9.")
    row = _assignment_row_spans(_spans(), chars)
    assert [s["content"] for s in row] == ["See ", "P_{F}^{2} = 4", ", ", "P_{F}^{3} = 5", ", and ", "P_{F}^{5} = 9."]
    assert _assignment_row_spans(row, chars) == row
    bad = _spans()
    bad[1]["styles"] = ["subscript"]
    assert _assignment_row_spans(bad, chars) == bad
    for bad_txt in (
        "\U0001d4432\U0001d439=4,\U0001d4433\U0001d439=5,and\U0001d4435\U0001d439=90.",
        "\U0001d4432\U0001d439=4,\U0001d4433\U0001d439=6,and\U0001d4435\U0001d439=9.",
        "\U0001d4432\U0001d439=4,\U0001d4433\U0001d439=5.",
        "",
    ):
        assert _assignment_row_spans(_spans(), _native_scripts(bad_txt)) == _spans()

    # Contiguous decimal unit checks
    def _dglyphs(text: str) -> list[dict[str, Any]]:
        return [
            {"char": s, "bbox": (i * 4, 0, i * 4 + 4, 10), "origin": (i * 4, 8), "font": {"size": 10}}
            for i, s in enumerate(text)
        ]

    src_ok = _dglyphs("Rx=12.03kg")
    assert _contiguous_decimal_unit(src_ok, "Rx", "12.03kg")
    for bad_src in (src_ok + src_ok, _dglyphs("Rx=12.30kg"), _dglyphs("Rx=12.03kgs")):
        assert not _contiguous_decimal_unit(bad_src, "Rx", "12.03kg")
    for idx, edit in [
        (5, {"origin": (20, 6)}),
        (5, {"bbox": (22, 0, 24, 10)}),
        (6, {"rotation": 90}),
        (5, {"text_render_mode": 3}),
    ]:
        mut = _dglyphs("Rx=12.03kg")
        mut[idx].update(edit)
        assert not _contiguous_decimal_unit(mut, "Rx", "12.03kg")

    # Statistical clause splitter
    assert _stat_clauses(r"F(3,44)=7.28,\;p<.01, \quad \eta^{2} = .11.") == [
        "F(3,44) = 7.28",
        "p < .01",
        r"\eta^{2} = .11.",
    ]
    for untouched in (r"F(3,44)=7.28,\;p<.01, z = 9", "a=b", r"p\leq.01", "F(1,2)=-3.1", "SD = 7.0"):
        assert _stat_clauses(untouched) is None

