"""Compatibility shim re-exporting docvortex.postprocess.hybrid.segmentation."""

from __future__ import annotations

import json
import sys

from docvortex.postprocess.hybrid.segmentation import (
    LABEL,
    MAX_OFFSET,
    MIN_GAP,
    Record,
    plan,
    plan_caption_split,
)

__all__ = [
    "LABEL",
    "MAX_OFFSET",
    "MIN_GAP",
    "Record",
    "plan",
    "plan_caption_split",
]

if __name__ == "__main__":
    json.dump([plan(case) for case in json.load(sys.stdin)], sys.stdout, allow_nan=False)
