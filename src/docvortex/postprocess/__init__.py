"""将严格 ModelJson 转换并增强为 MiddleJson 的后处理层。"""

from __future__ import annotations

from .hybrid import (
    ContinuationResolver,
    ParagraphCandidate,
    extract_shaded_container_rects,
    plan_caption_split,
    project_hybrid_middle_json,
)

__all__ = [
    "ContinuationResolver",
    "ParagraphCandidate",
    "extract_shaded_container_rects",
    "plan_caption_split",
    "project_hybrid_middle_json",
]
