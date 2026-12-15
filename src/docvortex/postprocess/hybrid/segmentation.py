"""Deterministic two-figure caption segmentation planner using native ink corridors."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any

Record = dict[str, Any]
LABEL = re.compile(r"(?:ExtendedData|Supplementary)?Fig(?:ure)?\.?((?:[A-Z]\.)?\d+[a-z]?)[|:.]", re.IGNORECASE)
MAX_OFFSET = 0.035
MIN_GAP = 0.003


def _valid(box: list[float]) -> bool:
    return len(box) == 4 and all(math.isfinite(n) and 0 <= n <= 1 for n in box) and box[0] < box[2] and box[1] < box[3]


def _rows(ink: list[Record]) -> list[list[Record]]:
    tolerance = median(g["box"][3] - g["box"][1] for g in ink) * 0.45
    rows: list[list[Record]] = []
    for g in sorted(ink, key=lambda g: (g["baseline"], g["box"][0], g["id"])):
        if not rows or g["baseline"] - rows[-1][0]["baseline"] > tolerance:
            rows.append([])
        rows[-1].append(g)
    return [sorted(row, key=lambda g: (g["box"][0], g["id"])) for row in rows]


def _corridors(ink: list[Record], start: float, end: float) -> list[tuple[float, float]]:
    """Complement of the union of all ink projections, including short and last lines."""
    gaps: list[tuple[float, float]] = []
    edge = start
    for g in sorted(ink, key=lambda g: g["box"][0]):
        x, _, right, _ = g["box"]
        if x - edge >= MIN_GAP:
            gaps.append((edge, x))
        edge = max(edge, right)
    return [(a, b) for a, b in gaps if start < a < b < end]


def _evaluate(rows: list[list[Record]], cut: float, start: float) -> Record:
    columns = [[[g for g in row if (g["box"][0] >= cut) == right] for row in rows] for right in (False, True)]
    labels: list[str] = []
    for col in columns:
        text = "".join(g["char"] for g in col[0])
        label = LABEL.match(text)
        if not label or len(LABEL.findall(text)) != 1 or label.end() == len(text):
            return {"reason": "missing_or_ambiguous_label"}
        labels.append(label[1].casefold())
    if labels[0] == labels[1]:
        return {"reason": "same_label"}
    for col, edge in zip(columns, (start, cut), strict=True):
        first = col[0][0]["box"][0]
        if abs(first - edge) > 0.025 or not any(row and abs(row[0]["box"][0] - first) < 0.006 for row in col[1:]):
            return {"reason": "unconfirmed_line_start"}
    return {"reason": "supported", "labels": labels, "members": [[g["id"] for row in col for g in row] for col in columns]}


def plan(case: Record) -> Record:
    """Choose only a unique, ink-free corridor supported by independent label starts."""
    ink = case["ink"]
    left, right, caption = case["boxes"]
    result: Record = {"cut": None, "candidates": [], "rows": []}
    if not all(_valid(b) for b in case["boxes"]) or not ink or case.get("incomplete"):
        return {**result, "reason": "missing_geometry"}
    if len({g["id"] for g in ink}) != len(ink) or any(
        not _valid(g["box"])
        or not 0 <= g["baseline"] <= 1
        or not g["char"].strip()
        or not caption[0] <= (g["box"][0] + g["box"][2]) / 2 <= caption[2]
        or not caption[1] <= (g["box"][1] + g["box"][3]) / 2 <= caption[3]
        for g in ink
    ):
        return {**result, "reason": "invalid_ink"}
    rows = _rows(ink)
    result["rows"] = [[min(g["box"][1] for g in row), max(g["box"][3] for g in row)] for row in rows]
    if not (
        0 <= right[0] - left[2] <= 0.06
        and abs(left[3] - right[3]) <= 0.025
        and 0 <= caption[1] - max(left[3], right[3]) <= 0.03
        and caption[0] <= (left[0] + left[2]) / 2 < (right[0] + right[2]) / 2 <= caption[2]
    ):
        return {**result, "reason": "unrelated_visuals"}
    visual = (left[2] + right[0]) / 2
    for a, b in _corridors(ink, caption[0], caption[2]):
        mid = (a + b) / 2
        if abs(mid - visual) > MAX_OFFSET:
            continue
        # Preserve a safe existing cut. Otherwise use the center of the free interval.
        cut = visual if a + MIN_GAP / 2 <= visual <= b - MIN_GAP / 2 else mid
        result["candidates"].append({"gap": [a, b], "cut": cut, **_evaluate(rows, cut, caption[0])})
    supported = [c for c in result["candidates"] if c["reason"] == "supported"]
    if len(supported) != 1:
        return {**result, "reason": "ambiguous" if supported else "no_supported_gap"}
    best = supported[0]
    return {**result, "cut": best["cut"], "members": best["members"], "labels": best["labels"], "reason": "two_labels"}


plan_caption_split = plan

__all__ = [
    "LABEL",
    "MAX_OFFSET",
    "MIN_GAP",
    "Record",
    "plan",
    "plan_caption_split",
]
