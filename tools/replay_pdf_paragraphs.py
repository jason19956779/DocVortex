"""Compatibility shim re-exporting docvortex.postprocess.hybrid.paragraphs."""

from __future__ import annotations

from docvortex.postprocess.hybrid.paragraphs import (
    BoundaryKind,
    ContinuationDecision,
    ContinuationResolver,
    ParagraphCandidate,
    ResolverMode,
    _starts_list_or_heading_item,
    extract_paragraph_candidates,
    resolve_paragraph_continuations,
)

__all__ = [
    "BoundaryKind",
    "ContinuationDecision",
    "ContinuationResolver",
    "ParagraphCandidate",
    "ResolverMode",
    "_starts_list_or_heading_item",
    "extract_paragraph_candidates",
    "resolve_paragraph_continuations",
]
