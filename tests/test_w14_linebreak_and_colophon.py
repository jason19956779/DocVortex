"""Unit tests for Wave 14 digit-hyphen/em-dash line breaks and CIP colophon code-block demotion."""

from __future__ import annotations

from docvortex.foundation._text import resolve_text_line_boundary
from docvortex.postprocess.hybrid.stage1b import _demote_colophon_code_blocks


def test_digit_hyphen_and_em_dash_line_boundaries() -> None:
    assert resolve_text_line_boundary("Qwen3-", next_content="VL (Bai et al., 2025)") == ("Qwen3-", "")
    assert resolve_text_line_boundary("DINOv2-", next_content="Large (Oquab et al., 2024)") == ("DINOv2-", "")
    assert resolve_text_line_boundary("3-", next_content="dimensional mesh") == ("3-", "")
    assert resolve_text_line_boundary("3-", next_content="and 4-year cohorts") == ("3-", " ")
    assert resolve_text_line_boundary("outlook—", next_content="referred to later") == ("outlook—", "")
    assert resolve_text_line_boundary("outlook —", next_content="referred to later") == ("outlook —", " ")


def test_demote_colophon_code_blocks_positive_and_negatives() -> None:
    colophon = (
        "For information:\n"
        "Sage Publications, Inc.\n"
        "Library of Congress Cataloging-in-Publication Data\n"
        "ISBN 0-7619-2398-5 (cloth: alk. paper)\n"
        "01 02 03 04 05 10 9 8 7 6 5 4 3 2 1\n"
        "Typesetter: Janelle LeMaster"
    )
    pages = [
        {
            "page_idx": 1,
            "blocks": [
                {
                    "index": 3,
                    "type": "code",
                    "sub_type": "code",
                    "guess_lang": "txt",
                    "bbox": [0.0, 0.1, 1.0, 0.8],
                    "content": [{"type": "code_body", "content": colophon, "bbox": [0.0, 0.1, 1.0, 0.8]}],
                },
                {
                    "index": 4,
                    "type": "code",
                    "sub_type": "algorithm",
                    "guess_lang": "txt",
                    "bbox": [0.0, 0.1, 1.0, 0.8],
                    "content": [{"type": "code_body", "content": colophon, "bbox": [0.0, 0.1, 1.0, 0.8]}],
                },
                {
                    "index": 5,
                    "type": "code",
                    "sub_type": "code",
                    "guess_lang": "python",
                    "bbox": [0.0, 0.1, 1.0, 0.8],
                    "content": [{"type": "code_body", "content": colophon, "bbox": [0.0, 0.1, 1.0, 0.8]}],
                },
                {
                    "index": 6,
                    "type": "code",
                    "sub_type": "code",
                    "guess_lang": "txt",
                    "bbox": [0.0, 0.1, 1.0, 0.8],
                    "content": [
                        {
                            "type": "code_body",
                            "content": "You are a helpful AI assistant.\nISBN 0-7619-2398-5\nAll rights reserved\nreturn {}",
                            "bbox": [0.0, 0.1, 1.0, 0.8],
                        }
                    ],
                },
                {
                    "index": 7,
                    "type": "code",
                    "sub_type": "code",
                    "guess_lang": "txt",
                    "bbox": [0.0, 0.1, 1.0, 0.8],
                    "content": [
                        {
                            "type": "code_body",
                            "content": "System Prompt:\nYou are a Senior Research Lead auditing papers.",
                            "bbox": [0.0, 0.1, 1.0, 0.8],
                        }
                    ],
                },
            ],
        }
    ]
    demoted = _demote_colophon_code_blocks(pages)
    assert demoted == ["1/3"]
    b3 = pages[0]["blocks"][0]
    assert b3["type"] == "text"
    assert "sub_type" not in b3
    assert "guess_lang" not in b3
    assert b3["_stage1b_isolated"] is True
    assert "Library of Congress Cataloging-in-Publication Data" in b3["content"][0]["content"]
    assert "\n\n" in b3["content"][0]["content"]
    for idx in (1, 2, 3, 4):
        assert pages[0]["blocks"][idx]["type"] == "code"
