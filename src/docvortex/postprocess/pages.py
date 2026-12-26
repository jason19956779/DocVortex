"""严格 ModelJson 到 PageInfo 列表的唯一转换边界。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import TypeAdapter

from .lists import fix_office_index_title_blocks, fix_office_paragraph_titles
from .page_blocks import process_page_blocks
from .paragraphs import merge_para_text_blocks
from .pdf_figures import repair_pdf_layout
from .pdf_footnotes import link_page_footnotes
from ..content.table import merge_table
from ..schema import BlockType, ModelJson, PageInfo
from ..foundation.language import _code_language_model_scope

PAGE_INFO_LIST_ADAPTER = TypeAdapter(list[PageInfo])
_CONTAINER_BLOCK_TYPES = {
    BlockType.IMAGE,
    BlockType.TABLE,
    BlockType.CHART,
    BlockType.CODE,
    BlockType.LIST,
    BlockType.INDEX,
}
_FIGURE_CAPTION_TYPES = {BlockType.IMAGE_CAPTION, BlockType.CHART_CAPTION}


def _document_uses_bbox(model_list: list[list[dict[str, Any]]]) -> bool:
    """按整份文档是否出现 bbox 判定 PDF/Office，避免空白首页误判。"""
    return any(
        block.get("bbox") is not None for page_model_list in model_list for block in page_model_list if isinstance(block, dict)
    )


def _remove_private_block_metadata(block: dict[str, Any]) -> None:
    """递归清除对象化边界之前仅供 Analyze 计算使用的临时字段。"""
    for field_name in (
        "lines",
        "_lines",
        "angle",
        "score",
        "label",
        "_reference_start",
        "_paragraph_boundary",
        "_caption_fragment",
        "_stage1b_isolated",
        "_native_annotation_parent_bbox",
        "_native_image_ready",
        "_pdf_structure",
    ):
        block.pop(field_name, None)
    content = block.get("content")
    if isinstance(content, list):
        for child in content:
            if isinstance(child, dict):
                _remove_private_block_metadata(child)


def _blocks_to_raw_page_info(
    page_model_list: list[dict[str, Any]],
    *,
    page_idx: int,
    use_bbox: bool,
) -> dict[str, Any]:
    """运行单页后处理流水线并保留 raw dict，供跨页处理继续消费。"""
    page_blocks = process_page_blocks(page_model_list, use_bbox=use_bbox)
    page_blocks.sort(key=lambda block: block["index"])
    return {"page_idx": page_idx, "blocks": page_blocks}


def blocks_to_page_info(
    page_model_list: list[dict[str, Any]],
    *,
    page_idx: int = 0,
    use_bbox: bool | None = None,
) -> PageInfo:
    """无副作用地把单页 raw blocks 转换为严格 PageInfo 对象。"""
    copied_blocks = deepcopy(page_model_list)
    resolved_use_bbox = _document_uses_bbox([copied_blocks]) if use_bbox is None else use_bbox
    if not resolved_use_bbox:
        fix_office_paragraph_titles([copied_blocks])
        fix_office_index_title_blocks([copied_blocks])
    raw_page = _blocks_to_raw_page_info(
        copied_blocks,
        page_idx=page_idx,
        use_bbox=resolved_use_bbox,
    )
    for block in raw_page["blocks"]:
        _remove_private_block_metadata(block)
    return PageInfo.model_validate(raw_page)


def _sanitize_fragment_links(raw_pages: list[dict[str, Any]]) -> None:
    """Drop invalid or dangling continues_from links produced by heuristics before strict validation."""
    available: dict[tuple[int, int, int | None], str] = {}
    claimed: set[tuple[int, int, int | None]] = set()
    for page in raw_pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_idx = block.get("index")
            block_type = block.get("type")
            fragments: list[tuple[int | None, dict[str, Any]]] = [(None, block)]
            if block_type in _CONTAINER_BLOCK_TYPES and isinstance(block.get("content"), list):
                fragments.extend(
                    (child_idx, child)
                    for child_idx, child in enumerate(block["content"])
                    if isinstance(child, dict)
                )
            for child_index, fragment in fragments:
                frag_type = fragment.get("type")
                target = fragment.get("continues_from")
                if target is not None:
                    valid = False
                    if (
                        isinstance(target, dict)
                        and set(target) <= {"page_idx", "block_index", "child_index"}
                        and type(target.get("page_idx")) is int
                        and target["page_idx"] >= 0
                        and type(target.get("block_index")) is int
                        and target["block_index"] >= 0
                        and (
                            target.get("child_index") is None
                            or (type(target["child_index"]) is int and target["child_index"] >= 0)
                        )
                        and not (child_index is not None and frag_type == BlockType.TEXT)
                        and not fragment.get("anchor")
                        and not fragment.get("continues_prev")
                    ):
                        key = (target["page_idx"], target["block_index"], target.get("child_index"))
                        source_type = available.get(key)
                        same_role = source_type is not None and (
                            source_type == frag_type or {source_type, frag_type} <= _FIGURE_CAPTION_TYPES
                        )
                        page_gap = page_idx - target["page_idx"]
                        allowed_gap = page_gap == 1 if frag_type == BlockType.PAGE_FOOTNOTE else page_gap == 0
                        if (
                            same_role
                            and allowed_gap
                            and key not in claimed
                            and (child_index is None) == (target.get("child_index") is None)
                        ):
                            claimed.add(key)
                            valid = True
                    if not valid:
                        fragment.pop("continues_from", None)
                if type(block_idx) is int and isinstance(frag_type, str):
                    available[(page_idx, block_idx, child_index)] = frag_type


def model_json_to_pages(model_json: ModelJson, *, structure_extension: dict | None = None) -> list[PageInfo]:
    """从严格 ModelJson 无副作用地构造可递归序列化的 PageInfo。"""
    page_indices = model_json.resolved_page_indices
    copied_model_list = deepcopy(model_json.pages)
    use_bbox = _document_uses_bbox(copied_model_list)
    if not use_bbox:
        fix_office_paragraph_titles(copied_model_list)
        fix_office_index_title_blocks(copied_model_list)

    with _code_language_model_scope():
        raw_pages = [
            _blocks_to_raw_page_info(
                page_model_list,
                page_idx=page_idx,
                use_bbox=use_bbox,
            )
            for page_model_list, page_idx in zip(copied_model_list, page_indices, strict=True)
        ]
    if use_bbox:
        figure_pages = repair_pdf_layout(raw_pages) if model_json.metadata.file_suffix == "pdf" else None
        merge_para_text_blocks(raw_pages, figure_pages=figure_pages)
        merge_table(raw_pages)
        if model_json.metadata.file_suffix == "pdf":
            link_page_footnotes(raw_pages)

    if any("_pdf_structure" in block for page in raw_pages for block in page["blocks"]):
        from .pdf_structure import finish_structure_pages

        finish_structure_pages(raw_pages, structure_extension)

    _sanitize_fragment_links(raw_pages)
    for page in raw_pages:
        for block in page["blocks"]:
            _remove_private_block_metadata(block)
    return PAGE_INFO_LIST_ADAPTER.validate_python(raw_pages)
