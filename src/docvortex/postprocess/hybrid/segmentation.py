"""Deterministic two-figure caption segmentation planner using native ink corridors."""

from __future__ import annotations

from ...document.pdf.layout import (
    LABEL,
    MAX_OFFSET,
    MIN_GAP,
    Record,
    _caption_corridors as _corridors,
    _caption_rows as _rows,
    _evaluate_caption_cut as _evaluate,
    _valid_caption_box as _valid,
    plan_caption_split,
)

plan = plan_caption_split

__all__ = [
    "LABEL",
    "MAX_OFFSET",
    "MIN_GAP",
    "Record",
    "_corridors",
    "_evaluate",
    "_rows",
    "_valid",
    "plan",
    "plan_caption_split",
]
