"""Production Hybrid PDF ModelJson -> MiddleJson projection with opt-in seam resolver hook."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from typing import Any

from ...schema import MiddleJson, ModelJson
from .. import document as base_document
from .. import pages as pipeline
from ..pdf_figures import is_figure_page
from .headings import apply_hybrid_heading_hierarchy
from .paragraphs import (
    ContinuationResolver,
    ResolverMode,
    _same_page_isolated_bridge,
    extract_paragraph_candidates,
    link_side_float_wraparound_paragraphs,
    resolve_paragraph_continuations,
)
from .refinement import apply_hybrid_refinements
from .roles import _decide, _profile, _project
from .stage1b import apply_stage1b_roles
from .views import Block, _id, _trace


def project_hybrid_middle_json(
    model: ModelJson,
    *,
    continuation_resolver: ContinuationResolver | None = None,
    resolver_mode: ResolverMode = "hybrid",
    page_containers: dict[int, list[list[float]]] | None = None,
    enable_stage1b_roles: bool | None = None,
    pdf_outline: Sequence[Mapping[str, Any]] | None = None,
    pdf_document: Any | None = None,
    ocr_page_indices: Collection[int] | None = None,
) -> tuple[MiddleJson, Block]:
    """Build a MiddleJson via Hybrid layout profiling, filtered views, and optional continuation adjudication."""
    if model.metadata.file_suffix != "pdf":
        raise ValueError("Hybrid projection is only supported for PDF documents")

    extensions = deepcopy(model.extensions)
    if "docvortex_pdf_structure" in extensions:
        return base_document.model_json_to_middle_json(model), {"tagged_fallback": True}

    with pipeline._code_language_model_scope():
        pages = [
            pipeline._blocks_to_raw_page_info(deepcopy(blocks), page_idx=idx, use_bbox=True)
            for blocks, idx in zip(model.pages, model.resolved_page_indices, strict=True)
        ]

    if any("_pdf_structure" in b for p in pages for b in p["blocks"]):
        return base_document.model_json_to_middle_json(model), {"tagged_fallback": True}

    profile = _profile(pages)
    pipeline.repair_pdf_layout(pages)
    report: Block = {"profile": profile, "decisions": {}, "chains": [], "vetoes": []}
    for page in pages:
        choices = _decide(page, profile["body_pitch"])
        report["decisions"][str(page["page_idx"])] = choices
        report["chains"].extend(_project(page, choices))

    use_stage1b = (resolver_mode != "disabled") if enable_stage1b_roles is None else enable_stage1b_roles
    if use_stage1b:
        report["stage1b_roles"] = apply_stage1b_roles(
            pages,
            body_pitch=profile["body_pitch"],
            page_containers=page_containers,
        )

    resolved_outline = pdf_outline
    if resolved_outline is None:
        audit_ext = extensions.get("docvortex_pdf_audit")
        if isinstance(audit_ext, dict) and isinstance(audit_ext.get("pdf_outline"), list):
            resolved_outline = audit_ext["pdf_outline"]
    report["headings"] = apply_hybrid_heading_hierarchy(pages, pdf_outline=resolved_outline)

    figures = {p["page_idx"] for p in pages if is_figure_page(p["blocks"])}
    full = _trace(pages, figures, filtered=False)
    filtered = _trace(pages, figures, filtered=True)
    report.update(full=full, filtered=filtered)

    candidates = extract_paragraph_candidates(pages, figures, full, filtered)
    pipeline.merge_para_text_blocks(pages, figure_pages=figures)
    for page in pages:
        for block in page["blocks"]:
            if block["type"] != "text" or not block.get("continues_prev"):
                continue
            key = _id(page["page_idx"], block)
            # Never invent a link to a predecessor the renderer cannot reach.
            before, after = full.get(key, {}), filtered.get(key, {})
            if block.get("_caption_fragment") or before.get("join") != after.get("join"):
                report["vetoes"].append(key)
                block.pop("continues_prev")

    pages_by_idx = {
        page["page_idx"]: page["blocks"]
        for page in pages
        if isinstance(page, dict) and type(page.get("page_idx")) is int and isinstance(page.get("blocks"), list)
    }
    for page in pages:
        for block in page["blocks"]:
            if block["type"] != "text" or block.get("continues_prev") or block.get("continues_from") is not None:
                continue
            key = _id(page["page_idx"], block)
            after_join = filtered.get(key, {}).get("join")
            if isinstance(after_join, str) and after_join:
                bridge = _same_page_isolated_bridge(pages_by_idx, key, after_join)
                if bridge is not None:
                    block["continues_from"] = {"page_idx": bridge[0], "block_index": bridge[1]}

    report["paragraph_links"] = resolve_paragraph_continuations(
        pages,
        candidates,
        full=full,
        filtered=filtered,
        resolver=continuation_resolver,
        mode=resolver_mode,
    )
    report["side_float_links"] = link_side_float_wraparound_paragraphs(pages)
    pipeline.merge_table(pages)
    pipeline.link_page_footnotes(pages)
    pipeline._sanitize_fragment_links(pages)
    for page in pages:
        for block in page["blocks"]:
            pipeline._remove_private_block_metadata(block)

    middle_json = MiddleJson(
        pages=pipeline.PAGE_INFO_LIST_ADAPTER.validate_python(pages),
        metadata=model.metadata.model_copy(deep=True),
        is_full_document=model.is_full_document,
        extensions=extensions,
    )
    doc_dict = middle_json.model_dump(mode="json", by_alias=True, exclude_none=True)
    local_idx_by_page_idx = {phys_idx: local_idx for local_idx, phys_idx in enumerate(model.resolved_page_indices)}
    ref_report = apply_hybrid_refinements(
        doc_dict,
        pdf_document=pdf_document,
        local_idx_by_page_idx=local_idx_by_page_idx,
        is_full_document=model.is_full_document,
        ocr_page_indices=ocr_page_indices,
    )
    report["refinements"] = ref_report
    if any(ref_report["counts"].values()):
        middle_json = MiddleJson.model_validate(doc_dict)
    return middle_json, report


__all__ = ["project_hybrid_middle_json"]
