"""各格式共用的逻辑块复制、延续合并与页面规划。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .context import claim_owned_document
from .sources import SourceNode

from ....content.table.content import _merge_table_content_with_columns
from ....content.table.grid import _TableColumnMapping
from ....content.inline import inline_plain_text, join_inline_spans
from ....foundation._text import collect_attested_hyphen_compounds
from ...contracts import RenderMode
from ....schema import (
    MERGE_TRANSPARENT_BLOCK_TYPES,
    BlockType,
    ContinuableTextBlockBase,
    InlineContentBlock,
    ListBlock,
    MiddleJson,
    PageBlock,
    InlineSpan,
    RefTextBlock,
    TableBlock,
    TextBlock,
    ChartBlock,
    CodeBlock,
    ImageBlock,
)


@dataclass(slots=True)
class PlannedBlock:
    """保存一个待渲染块及其来源页和文本延续片段。"""

    page_idx: int
    block: PageBlock
    text_contents: list[list[InlineSpan]] = field(default_factory=list)
    removed: bool = False
    sources: SourceNode | None = None
    attested_compounds: frozenset[tuple[str, str]] = frozenset()


def _collect_document_attested_compounds(pages: list[list[PlannedBlock]]) -> frozenset[tuple[str, str]]:
    texts: list[str] = []
    for page in pages:
        for planned in page:
            block = planned.block
            if isinstance(block, InlineContentBlock):
                texts.append(inline_plain_text(block.content))
            elif isinstance(block, ListBlock):
                for item in block.content:
                    texts.append(inline_plain_text(item.content))
            elif isinstance(block, (ImageBlock, ChartBlock, TableBlock, CodeBlock)):
                for child in block.content:
                    if isinstance(child, InlineContentBlock):
                        texts.append(inline_plain_text(child.content))
    return collect_attested_hyphen_compounds(texts) if texts else frozenset()


def build_render_plan(
    middle_json: MiddleJson,
    mode: RenderMode = RenderMode.DEFAULT,
    *,
    include_source_map: bool = False,
) -> list[list[PlannedBlock]]:
    """深拷贝 MiddleJson，并按模式生成不污染输入的逐页逻辑块计划。"""
    owned = claim_owned_document(middle_json)
    copied = middle_json if owned else middle_json.model_copy(deep=True)
    pages = [
        [
            PlannedBlock(
                page_idx=page.page_idx,
                block=block,
                sources=SourceNode.capture(block, page.page_idx, block.index) if include_source_map else None,
                text_contents=[block.content] if isinstance(block, ContinuableTextBlockBase) else [],
            )
            for block in page.blocks
        ]
        for page in copied.pages
    ]
    attested_compounds = _collect_document_attested_compounds(pages)
    if attested_compounds:
        for page in pages:
            for planned in page:
                planned.attested_compounds = attested_compounds
    flattened = [planned for page in pages for planned in page]
    linked_blocks, linked_destinations = _merge_linked_fragments(flattened, mode, attested_compounds=attested_compounds)
    _merge_continued_text_blocks(
        flattened,
        mode,
        linked_blocks=linked_blocks,
        linked_destinations=linked_destinations,
        copy_on_merge=owned,
        attested_compounds=attested_compounds,
    )
    _merge_continued_list_blocks(flattened, mode, copy_on_merge=owned)
    if mode is RenderMode.DEFAULT:
        _merge_continued_table_blocks(flattened, linked_blocks)
    return pages


@dataclass(slots=True)
class _Fragment:
    parent: PlannedBlock
    block: InlineContentBlock
    child_index: int | None = None

    @property
    def source(self) -> SourceNode | None:
        source = self.parent.sources
        if source is None or self.child_index is None:
            return source
        return source.children[self.child_index]


def _merge_linked_fragments(
    blocks: list[PlannedBlock],
    mode: RenderMode,
    *,
    attested_compounds: frozenset[tuple[str, str]] | None = None,
) -> tuple[set[int], dict[int, PlannedBlock]]:
    """Reflow explicit continuations while keeping each physical source in the trace."""
    addresses: dict[tuple[int, int, int | None], _Fragment] = {}
    chains: dict[int, list[_Fragment]] = {}
    for parent in blocks:
        if parent.removed:
            continue
        block = parent.block
        if isinstance(block, (ImageBlock, ChartBlock, TableBlock, CodeBlock)):
            fragments = [
                _Fragment(parent, child, i) for i, child in enumerate(block.content) if isinstance(child, InlineContentBlock)
            ]
        elif isinstance(block, InlineContentBlock):
            fragments = [_Fragment(parent, block)]
        else:
            continue
        for fragment in fragments:
            target = getattr(fragment.block, "continues_from", None)
            if target is not None and (mode is not RenderMode.FULL or target.page_idx == parent.page_idx):
                previous = addresses.get((target.page_idx, target.block_index, target.child_index))
                if previous is not None:
                    chain = chains.pop(id(previous.block), [previous])
                    chain.append(fragment)
                    chains[id(fragment.block)] = chain
            addresses[(parent.page_idx, block.index, fragment.child_index)] = fragment

    removals: dict[int, tuple[PlannedBlock, set[int]]] = {}
    linked_blocks = set()
    linked_destinations: dict[int, PlannedBlock] = {}
    for chain in chains.values():
        linked_blocks.update(id(fragment.parent) for fragment in chain)
        # Captions follow the final panel. Root text and notes stay at the first fragment.
        destination = chain[0] if chain[0].child_index is None else chain[-1]
        if isinstance(destination.block, TextBlock):
            for fragment in chain:
                if isinstance(fragment.parent.block, TextBlock):
                    linked_destinations[id(fragment.parent)] = destination.parent
        content = join_inline_spans((fragment.block.content for fragment in chain), attested_compounds=attested_compounds)
        source = destination.source
        if source is not None:
            source.refs = [ref for fragment in chain if fragment.source is not None for ref in fragment.source.refs]
        if isinstance(destination.block, TextBlock):
            destination.parent.text_contents = [content]
        else:
            replacement = destination.block.model_copy(
                update={"content": content, "continues_from": None, "anchor": getattr(chain[0].block, "anchor", None)}
            )
            if destination.child_index is None:
                destination.parent.block = replacement
            else:
                parent = destination.parent
                children = list(parent.block.content)
                children[destination.child_index] = replacement
                parent.block = parent.block.model_copy(update={"content": children})
        for fragment in chain:
            if fragment is destination:
                continue
            if fragment.child_index is None:
                fragment.parent.removed = True
            else:
                _, indices = removals.setdefault(id(fragment.parent), (fragment.parent, set()))
                indices.add(fragment.child_index)

    for parent, indices in removals.values():
        parent.block = parent.block.model_copy(
            update={"content": [child for i, child in enumerate(parent.block.content) if i not in indices]}
        )
        if parent.sources is not None:
            parent.sources.children = [node for i, node in enumerate(parent.sources.children) if i not in indices]
    return linked_blocks, linked_destinations


def _merge_continued_text_blocks(
    blocks: list[PlannedBlock],
    mode: RenderMode,
    *,
    linked_blocks: set[int],
    linked_destinations: dict[int, PlannedBlock] | None = None,
    copy_on_merge: bool = False,
    attested_compounds: frozenset[tuple[str, str]] | None = None,
) -> None:
    """将续文接入前序正文或正文列表直属末项，保留物理来源及 FULL 的跨页分段。"""
    previous_text: PlannedBlock | None = None
    previous_reference: PlannedBlock | None = None
    copied_lists: set[int] = set()
    destinations = linked_destinations or {}
    for current in blocks:
        is_text = isinstance(current.block, TextBlock)
        if is_text and id(current) in linked_blocks:
            previous_text = destinations.get(id(current), current if not current.removed else None)
            previous_reference = None
            continue
        is_reference = isinstance(current.block, RefTextBlock)
        previous = previous_text if is_text else previous_reference if is_reference else None
        anchored = is_text and isinstance(current.block.anchor, str) and bool(current.block.anchor.strip())
        if (
            not current.removed
            and isinstance(current.block, ContinuableTextBlockBase)
            and current.block.continues_prev is True
            and not anchored
            and previous is not None
            and not (mode is RenderMode.FULL and previous.page_idx != current.page_idx)
        ):
            if isinstance(previous.block, ListBlock):
                # 所有格式都直接读取列表成员；只复制实际修改的列表，兼容所有权优化。
                if copy_on_merge and id(previous) not in copied_lists:
                    previous.block = previous.block.model_copy(deep=True)
                    copied_lists.add(id(previous))
                tail = previous.block.content[-1]
                tail.content = join_inline_spans(
                    [tail.content, *current.text_contents], attested_compounds=attested_compounds
                )
                if previous.sources is not None and current.sources is not None:
                    previous.sources.children[-1].refs.extend(current.sources.refs)
            else:
                previous.text_contents.extend(current.text_contents)
            if previous.sources is not None and current.sources is not None:
                previous.sources.refs.extend(current.sources.refs)
            current.removed = True
        if is_text and not current.removed:
            previous_text = current
        elif isinstance(current.block, ListBlock):
            previous_text = (
                current
                if current.block.sub_type == BlockType.TEXT
                and current.block.content
                and isinstance(current.block.content[-1], TextBlock)
                else None
            )
        if is_reference:
            if not current.removed:
                previous_reference = current
        elif current.block.type not in MERGE_TRANSPARENT_BLOCK_TYPES:
            previous_reference = None


def _merge_continued_list_blocks(blocks: list[PlannedBlock], mode: RenderMode, *, copy_on_merge: bool = False) -> None:
    """把续接列表吸收到子类型一致的前序列表，参考文献可跨过合并透明块。"""
    previous_list: PlannedBlock | None = None
    previous_reference_list: PlannedBlock | None = None
    copied: set[int] = set()
    for current in blocks:
        if not isinstance(current.block, ListBlock):
            previous_list = None
            if current.block.type not in MERGE_TRANSPARENT_BLOCK_TYPES:
                previous_reference_list = None
            continue
        previous = previous_reference_list if current.block.sub_type == BlockType.REF_TEXT else previous_list
        if (
            not current.removed
            and current.block.continues_prev is True
            and previous is not None
            and previous.block.sub_type == current.block.sub_type
            and not (mode is RenderMode.FULL and previous.page_idx != current.page_idx)
        ):
            # EPUB 等渲染器仍读取原文档；只有实际修改的列表需要另建副本。
            if copy_on_merge and id(previous) not in copied:
                previous.block = previous.block.model_copy(deep=True)
                copied.add(id(previous))
            previous.block.content.extend(current.block.content)
            if previous.sources is not None and current.sources is not None:
                previous.sources.refs.extend(current.sources.refs)
                previous.sources.children.extend(current.sources.children)
            current.removed = True
        if not current.removed:
            previous_list = previous_reference_list = current


def _merge_continued_table_blocks(blocks: list[PlannedBlock], linked_blocks: set[int]) -> None:
    """按最近原片段及相邻物理页消费续表标记，安全拼接到当前累计表。"""
    previous_fragment: PlannedBlock | None = None
    merge_target: PlannedBlock | None = None
    previous_source_columns: _TableColumnMapping | None = None
    for current in blocks:
        if current.removed or not isinstance(current.block, TableBlock):
            continue
        if (
            current.block.continues_prev is True
            and previous_fragment is not None
            and previous_fragment.page_idx + 1 == current.page_idx
            and merge_target is not None
            and id(current) not in linked_blocks
            and id(merge_target) not in linked_blocks
        ):
            merged = _merge_table_content_with_columns(
                merge_target.block.model_dump(mode="python", exclude_none=True),
                current.block.model_dump(mode="python", exclude_none=True),
                previous_source_columns,
                check_relationship=False,
            )
            if merged is not None:
                try:
                    merged_block = TableBlock.model_validate(merged.table)
                except (TypeError, ValueError):
                    pass
                else:
                    _merge_table_sources(merge_target, current)
                    merge_target.block = merged_block
                    current.removed = True
                    previous_source_columns = merged.current_columns
        if not current.removed:
            # 失败或未标记时从当前片段重新累计，不能跳过它接回更早的表。
            merge_target = current
            previous_source_columns = None
        # 即使片段已被累计表消费，也必须推进原始前驱，保留物理页与列映射语义。
        previous_fragment = current


def _merge_table_sources(previous: PlannedBlock, current: PlannedBlock) -> None:
    """按成功续表的正文拼接和末页脚注替换同步来源，保留原始子路径。"""
    if previous.sources is None or current.sources is None:
        return
    previous.sources.refs.extend(current.sources.refs)
    kept = [
        (child, node)
        for child, node in zip(previous.block.content, previous.sources.children, strict=True)
        if child.type != BlockType.TABLE_FOOTNOTE
    ]
    current_children = list(zip(current.block.content, current.sources.children, strict=True))
    previous_body = next(node for child, node in kept if child.type == BlockType.TABLE_BODY)
    current_body = next(node for child, node in current_children if child.type == BlockType.TABLE_BODY)
    previous_body.refs.extend(current_body.refs)
    previous.sources.children = [node for _, node in kept] + [
        node for child, node in current_children if child.type == BlockType.TABLE_FOOTNOTE
    ]


__all__ = ["PlannedBlock", "build_render_plan"]
