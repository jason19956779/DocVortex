"""Deterministic Hybrid PDF post-processing (roles, views, Stage 1B, seam candidates, caption split)."""

from __future__ import annotations

from .paragraphs import (
    BoundaryKind,
    ContinuationDecision,
    ContinuationResolver,
    ParagraphCandidate,
    ResolverMode,
    extract_paragraph_candidates,
    resolve_paragraph_continuations,
)
from .projection import project_hybrid_middle_json
from .segmentation import plan_caption_split
from .stage1b import apply_stage1b_roles, extract_shaded_container_rects

__all__ = [
    "BoundaryKind",
    "ContinuationDecision",
    "ContinuationResolver",
    "ParagraphCandidate",
    "ResolverMode",
    "apply_stage1b_roles",
    "extract_paragraph_candidates",
    "extract_shaded_container_rects",
    "plan_caption_split",
    "project_hybrid_middle_json",
    "resolve_paragraph_continuations",
]
