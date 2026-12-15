from copy import deepcopy
from typing import Any

import pytest

from tools.replay_pdf_segmentation import plan


def _case() -> dict[str, Any]:
    ink = []
    for x, heading in ((0.1, "Figure3:First"), (0.51, "Figure4:Second")):
        for k, text in enumerate((heading, "illustration")):
            for i, ch in enumerate(text):
                start = x + i * 0.39 / len(text)
                y = 0.32 + k * 0.02
                ink.append(
                    {"id": len(ink), "box": [start, y, start + 0.389 / len(text), y + 0.01], "char": ch, "baseline": y + 0.01}
                )
    return {"boxes": [[0.1, 0.1, 0.475, 0.3], [0.485, 0.1, 0.9, 0.3], [0.1, 0.31, 0.9, 0.37]], "ink": ink}


def test_alternative_gutter_is_order_independent() -> None:
    case = _case()
    before = deepcopy(case)
    result = plan(case)
    assert case == before
    assert result["labels"] == ["3", "4"]
    assert 0.49 < result["cut"] < 0.51
    left, right = result["members"]
    assert left == list(range(25))
    assert right == list(range(25, len(case["ink"])))
    case["ink"].reverse()
    assert plan(case) == result


def test_keeps_safe_visual_boundary() -> None:
    case = _case()
    case["boxes"][0][2] = 0.49
    case["boxes"][1][0] = 0.51
    assert plan(case)["cut"] == 0.5


@pytest.mark.parametrize(
    "fault",
    ["same_label", "one_label", "duplicate", "no_rows", "missing", "bad_box", "crossing", "misaligned", "far", "one_row"],
)
def test_no_unsafe_partition(fault: str) -> None:
    case = _case()
    ink = case["ink"]
    if fault == "same_label":
        ink[31]["char"] = "3"
    elif fault == "one_label":
        ink[25]["char"] = "x"
    elif fault == "duplicate":
        ink.append(ink[0])
    elif fault == "no_rows":
        ink.clear()
    elif fault == "missing":
        case["incomplete"] = True
    elif fault == "bad_box":
        ink[0]["box"][1] = float("nan")
    elif fault == "crossing":
        ink.append({"id": 1000, "box": [0.48, 0.355, 0.52, 0.365], "char": "W", "baseline": 0.365})
    elif fault == "misaligned":
        case["boxes"][0][3] = 0.2
    elif fault == "far":
        case["boxes"][0][2] = 0.39
        case["boxes"][1][0] = 0.41
    elif fault == "one_row":
        case["ink"] = [g for g in ink if g["baseline"] < 0.34]
    assert plan(case)["cut"] is None
