"""Compatibility shim re-exporting docvortex.postprocess.hybrid.stage1b."""

from __future__ import annotations

from docvortex.postprocess.hybrid.stage1b import (
    apply_stage1b_roles,
    extract_shaded_container_rects,
)

__all__ = [
    "apply_stage1b_roles",
    "extract_shaded_container_rects",
]
