"""Unit tests for Wave 11 side-float caption attachment and wraparound paragraph linking."""

from __future__ import annotations

from typing import Any

from docvortex.postprocess.hybrid.paragraphs import link_side_float_wraparound_paragraphs
from docvortex.postprocess.pdf_figures import _attach_uncaptioned_visual_captions, repair_pdf_layout


def _text_block(
    index: int,
    bbox: list[float],
    text: str,
    *,
    styles: list[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "index": index,
        "type": "text",
        "bbox": bbox,
        "content": [{"type": "text", "content": text, "styles": styles or []}],
        **extra,
    }


def _image_block(
    index: int,
    bbox: list[float],
    *,
    extra_children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"index": index, "type": "image_body", "bbox": bbox, "content": "", "image_path": f"images/img_{index}.jpg"}
    ]
    if extra_children:
        content.extend(extra_children)
    return {"index": index, "type": "image", "bbox": bbox, "content": content}


def test_attach_side_float_caption_and_promote_caption_footnote() -> None:
    blocks = [
        _image_block(1, [0.116, 0.135, 0.589, 0.358]),
        _text_block(2, [0.627, 0.138, 0.854, 0.381], "Principles kept the first floor free for commu-"),
        _text_block(3, [0.115, 0.381, 0.261, 0.465], "Figure I–1: Overall view of Pruitt-Igoe."),
        _image_block(
            4,
            [0.411, 0.536, 0.884, 0.763],
            extra_children=[
                {
                    "index": 5,
                    "type": "image_footnote",
                    "bbox": [0.732, 0.787, 0.862, 0.858],
                    "content": [{"type": "text", "content": "Figure I–3: Actual 3d floor corridor.", "styles": []}],
                }
            ],
        ),
    ]
    repair_pdf_layout([{"page_idx": 0, "blocks": blocks}])

    assert [b["index"] for b in blocks] == [1, 2, 4]
    img1_children = blocks[0]["content"]
    assert len(img1_children) == 2
    assert img1_children[1]["type"] == "image_caption"
    assert img1_children[1]["content"][0]["content"].startswith("Figure I–1:")

    img4_children = blocks[2]["content"]
    assert len(img4_children) == 2
    assert img4_children[1]["type"] == "image_caption"
    assert img4_children[1]["content"][0]["content"].startswith("Figure I–3:")


def test_attach_uncaptioned_visual_captions_rejects_ambiguous_prose_and_blocked() -> None:
    # 1) Prose reference without delimiter must stay standalone.
    prose_blocks = [
        _image_block(0, [0.10, 0.10, 0.50, 0.30]),
        _text_block(1, [0.10, 0.32, 0.45, 0.36], "Figure 3 shows the overall layout."),
    ]
    _attach_uncaptioned_visual_captions(prose_blocks)
    assert len(prose_blocks) == 2
    assert len(prose_blocks[0]["content"]) == 1

    # 2) Two stacked/overlapping visuals both satisfying geometry -> ambiguous, do not attach.
    ambiguous_blocks = [
        _image_block(0, [0.10, 0.10, 0.50, 0.30]),
        _image_block(1, [0.10, 0.12, 0.50, 0.31]),
        _text_block(2, [0.10, 0.33, 0.45, 0.38], "Figure 1: Ambiguous owner."),
    ]
    _attach_uncaptioned_visual_captions(ambiguous_blocks)
    assert len(ambiguous_blocks) == 3

    # 3) Intervening block overlapping horizontally between visual and caption -> blocked.
    blocked_blocks = [
        _image_block(0, [0.10, 0.10, 0.50, 0.30]),
        _text_block(1, [0.10, 0.305, 0.45, 0.325], "Intervening body line."),
        _text_block(2, [0.10, 0.33, 0.45, 0.38], "Figure 2: Blocked caption."),
    ]
    _attach_uncaptioned_visual_captions(blocked_blocks)
    assert len(blocked_blocks) == 3
    assert len(blocked_blocks[0]["content"]) == 1

    # 4) Visual that already has a caption must not absorb another block.
    captioned_blocks = [
        _image_block(
            0,
            [0.10, 0.10, 0.50, 0.30],
            extra_children=[
                {
                    "index": 1,
                    "type": "image_caption",
                    "bbox": [0.10, 0.31, 0.45, 0.33],
                    "content": [{"type": "text", "content": "Figure 1: Existing.", "styles": []}],
                }
            ],
        ),
        _text_block(2, [0.10, 0.335, 0.45, 0.37], "Figure 2: Separate."),
    ]
    _attach_uncaptioned_visual_captions(captioned_blocks)
    assert len(captioned_blocks) == 2


def test_link_side_float_wraparound_paragraphs_links_adjacent_and_intervening() -> None:
    pages = [
        {
            "page_idx": 6,
            "blocks": [
                _image_block(1, [0.116, 0.135, 0.589, 0.358]),
                _text_block(2, [0.627, 0.138, 0.854, 0.381], "Keep the first floor free for commu-"),
                _text_block(4, [0.317, 0.383, 0.855, 0.457], "nity activity. Each building had corridors."),
                _text_block(5, [0.318, 0.475, 0.841, 0.511], "All the grounds were disassociated from the"),
                _image_block(6, [0.118, 0.537, 0.589, 0.765]),
                _text_block(7, [0.614, 0.513, 0.850, 0.739], "units, residents could not identify with them."),
            ],
        }
    ]
    linked = link_side_float_wraparound_paragraphs(pages)
    assert linked == ["6/4", "6/7"]
    b4 = next(b for b in pages[0]["blocks"] if b["index"] == 4)
    b7 = next(b for b in pages[0]["blocks"] if b["index"] == 7)
    assert b4.get("continues_prev") is True
    assert "continues_from" not in b4
    assert b7.get("continues_from") == {"page_idx": 6, "block_index": 5}
    assert "continues_prev" not in b7


def test_link_side_float_wraparound_paragraphs_negative_guards() -> None:
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                _image_block(0, [0.10, 0.10, 0.50, 0.35]),
                # Sentence-ending previous block -> do not link
                _text_block(1, [0.53, 0.10, 0.85, 0.25], "This sentence ends cleanly."),
                _text_block(2, [0.10, 0.26, 0.85, 0.32], "continuation lowercase after period"),
                # Colon-ending previous block -> do not link
                _text_block(3, [0.53, 0.33, 0.85, 0.36], "The factors are:"),
                _text_block(4, [0.10, 0.37, 0.85, 0.42], "first item continues below"),
                # Bold start -> do not link
                _text_block(5, [0.53, 0.43, 0.85, 0.47], "Incomplete lead clause"),
                _text_block(6, [0.10, 0.48, 0.85, 0.52], "bold continuation", styles=["bold"]),
                # List start -> do not link
                _text_block(7, [0.53, 0.53, 0.85, 0.57], "Incomplete lead clause"),
                _text_block(8, [0.10, 0.58, 0.85, 0.62], "1. first numbered item"),
                # Disjoint margin / insufficient overlap -> do not link
                _text_block(9, [0.53, 0.63, 0.85, 0.67], "Hyphenated wrap-"),
                _text_block(10, [0.10, 0.68, 0.55, 0.72], "ping fails margin test"),
            ],
        },
        {
            "page_idx": 1,
            "blocks": [
                _image_block(0, [0.10, 0.10, 0.50, 0.35]),
                _text_block(1, [0.53, 0.10, 0.85, 0.36], "Tagged wrap-", _pdf_structure=True),
                _text_block(2, [0.10, 0.37, 0.85, 0.45], "ping stays untouched", _pdf_structure=True),
            ],
        },
    ]
    assert link_side_float_wraparound_paragraphs(pages) == []
