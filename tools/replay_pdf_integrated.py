"""Compatibility shim delegating replay projection to docvortex.postprocess.hybrid.projection."""

from __future__ import annotations

from docvortex.postprocess.hybrid.paragraphs import ContinuationResolver, ResolverMode
from docvortex.postprocess.hybrid.projection import project_hybrid_middle_json
from docvortex.postprocess.hybrid.views import Block
from docvortex.schema import MiddleJson, ModelJson


def project(
    model: ModelJson,
    *,
    continuation_resolver: ContinuationResolver | None = None,
    resolver_mode: ResolverMode = "hybrid",
    page_containers: dict[int, list[list[float]]] | None = None,
    enable_stage1b_roles: bool | None = None,
) -> tuple[MiddleJson, Block]:
    if model.metadata.file_suffix != "pdf" or model.extensions:
        raise ValueError("Only untagged PDF experiment captures without extensions are supported")
    if any("_pdf_structure" in block for page in model.pages for block in page):
        raise ValueError("Tagged pages require separate processing")
    return project_hybrid_middle_json(
        model,
        continuation_resolver=continuation_resolver,
        resolver_mode=resolver_mode,
        page_containers=page_containers,
        enable_stage1b_roles=enable_stage1b_roles,
    )


__all__ = ["project"]
