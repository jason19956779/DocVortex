"""Filtered body-text reading-order tracing and hypothetical ownership replay."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..paragraphs import (
    TEXT_MERGE_TRANSPARENT_TYPES,
    _find_previous_text_block,
    merge_para_text_blocks,
)
from ..pdf_figures import is_figure_page, repair_pdf_layout

Block = dict[str, Any]
Pages = list[Block]
VISUALS = {"table", "chart", "image"}
SKIP = {"header", "footer", "page_number", "page_footnote", "aside_text", *VISUALS}


def _validate(pages: Pages) -> None:
    if not isinstance(pages, list) or not pages:
        raise ValueError("Expected a nonempty pre-repair page array")
    previous = -1
    has_lines = False
    for page in pages:
        if not isinstance(page, dict) or type(page.get("page_idx")) is not int or page["page_idx"] <= previous:
            raise ValueError("Expected strictly increasing original page indices")
        previous = page["page_idx"]
        if not isinstance(page.get("blocks"), list):
            raise TypeError("Missing block array")
        last = -1
        for block in page["blocks"]:
            if type(block.get("index")) is not int or block["index"] <= last or not block.get("type"):
                raise ValueError("Expected ordered, uniquely indexed source blocks")
            last = block["index"]
            if "_pdf_structure" in block:
                raise ValueError("Tagged structure requires a separate replay")
            has_lines |= block["type"] == "text" and bool(block.get("lines"))
    if not has_lines and any(b["type"] == "text" for p in pages for b in p["blocks"]):
        raise ValueError("Body replay needs raw line evidence before paragraph merging")


def _id(page: int, block: Block) -> str:
    return f"{page}/{block['index']}"


def _trace(pages: Pages, figures: set[int], *, filtered: bool) -> dict[str, Block]:
    """Run the same predicate on a disposable view. Keep barriers and original page numbers."""
    view = deepcopy(pages)
    view_by_page: dict[int, list[Block]] = {}
    ordered: list[tuple[int, int, Block]] = []
    events: list[Block] = []
    rows: dict[str, Block] = {}
    for page in view:
        idx = page["page_idx"]
        visible: list[Block] = []
        view_by_page[idx] = visible
        for block in page["blocks"]:
            key = _id(idx, block)
            role = block["type"]
            if filtered and block.get("_stage1b_isolated"):
                events.append({"id": key, "skip": "stage1b_isolated"})
                continue
            if role in (SKIP if filtered else TEXT_MERGE_TRANSPARENT_TYPES) and not block.get("_caption_fragment"):
                events.append({"id": key, "skip": role})
                if filtered:
                    continue
            elif role == "text" and not block.get("_caption_fragment"):
                ordered.append((idx, len(visible), block))
                prior = _find_previous_text_block(ordered, len(ordered) - 1)
                predecessor: str | None = None
                reason = "boundary" if events else "start"
                if prior:
                    prev_page, order, prev = prior
                    root = view_by_page[prev_page][order]
                    predecessor = _id(prev_page, root)
                    if prev is not root:
                        predecessor += f"/{len(root['content']) - 1}"
                        event = next(e for e in reversed(events) if e.get("barrier") == "list")
                        event["list_tail"] = predecessor
                    reason = "predicate"
                    if prev_page + 1 < idx and not all(i in figures for i in range(prev_page + 1, idx)):
                        reason = "page_gap"
                if block.get("continues_from") is not None:
                    reason = "explicit"
                elif block.get("_paragraph_boundary") or block.get("_reference_start"):
                    reason = "marked_boundary"
                elif "lines" not in block:
                    reason = "no_lines"
                elif filtered and block.get("anchor"):
                    reason = "anchor"
                    block["_paragraph_boundary"] = True
                rows[key] = {"candidate": predecessor, "context": events, "reason": reason, "block": block}
                events = []
                visible.append(block)
                continue
            else:
                events.append({"id": key, "barrier": "caption" if block.get("_caption_fragment") else role})
                if filtered and role == "code":
                    # Represent code as a hard stop for both lookahead and predecessor search.
                    # This sentinel exists only in the scratch stream.
                    block = {"type": "paragraph_title", "index": block["index"]}
            ordered.append((idx, len(visible), block))
            visible.append(block)
        page["blocks"] = visible
    merge_para_text_blocks(view, figure_pages=figures)
    for row in rows.values():
        block = row.pop("block")
        row["join"] = row["candidate"] if block.get("continues_prev") and row["reason"] != "no_lines" else None
        if row["reason"] == "predicate":
            row["reason"] = "accepted" if row["join"] else "predicate_rejected"
    return rows


def _changes(before: dict[str, Block], after: dict[str, Block]) -> list[str]:
    return sorted(
        key for key in before.keys() | after.keys() if before.get(key, {}).get("join") != after.get(key, {}).get("join")
    )


def _ownership(raw: Pages, repaired: Pages, baseline: dict[str, Block]) -> list[Block]:
    """Test each moved text fragment independently, holding other layout repairs fixed."""
    trials: list[Block] = []
    for position, (source, page) in enumerate(zip(raw, repaired, strict=True)):
        idx = page["page_idx"]
        original = {b["index"]: b for b in source["blocks"] if b["type"] == "text"}
        remaining = {b["index"] for b in page["blocks"]}
        for parent in page["blocks"]:
            if parent["type"] not in VISUALS:
                continue
            for pos, child in enumerate(parent["content"]):
                number = child.get("index")
                if not child["type"].endswith("_caption") or number not in original or number in remaining:
                    continue
                text = original[number]
                if any(text.get(k) != child.get(k) for k in ("bbox", "content")):
                    raise ValueError("Ambiguous source identity for moved caption")
                # The visual is opaque to body search. Keep its child links intact
                # and expose the original text only to this hypothetical traversal.
                alternative = list(repaired)
                blocks = list(page["blocks"])
                alternative[position] = {**page, "blocks": blocks}
                blocks.append(deepcopy(text))
                blocks.sort(key=lambda b: b["index"])
                figures = {p["page_idx"] for p in alternative if is_figure_page(p["blocks"])}
                other = _trace(alternative, figures, filtered=True)
                key = _id(idx, text)
                trials.append(
                    {
                        "source": key,
                        "owner": _id(idx, parent),
                        "child_position": pos,
                        "role": child["type"],
                        "bbox": child["bbox"],
                        "parent_bbox": parent["bbox"],
                        "continues_from": child.get("continues_from"),
                        "as_body": other[key],
                        "effects": [
                            {"id": k, "as_caption": baseline.get(k), "as_body": other.get(k)} for k in _changes(baseline, other)
                        ],
                    }
                )
    return trials


def _inventory(pages: Pages) -> dict[str, Block]:
    inventory: dict[str, Block] = {}
    for page in pages:
        for block in page["blocks"]:
            record: Block = {"role": block["type"], "bbox": block.get("bbox")}
            if block["type"] in VISUALS:
                record["children"] = [
                    {k: child.get(k) for k in ("index", "type", "bbox", "continues_from")} for child in block["content"]
                ]
            inventory[_id(page["page_idx"], block)] = record
    return inventory


def replay(raw: Pages) -> Block:
    """Replay baseline vs. filtered reading-order traversals and ownership trials on pre-repair pages."""
    _validate(raw)
    pages = deepcopy(raw)
    figures = repair_pdf_layout(pages)
    current = _trace(pages, figures, filtered=False)
    shadow = _trace(pages, figures, filtered=True)
    original = _inventory(raw)
    inventory = _inventory(pages)
    return {
        "figure_pages": sorted(figures),
        "inventory": inventory,
        "before_repair": {k: v for k, v in original.items() if inventory.get(k) != v},
        "current": current,
        "filtered": shadow,
        "changed_links": _changes(current, shadow),
        "changed_candidates": sorted(k for k in current if current[k]["candidate"] != shadow[k]["candidate"]),
        "ownership_trials": _ownership(raw, pages, shadow),
    }


__all__ = [
    "SKIP",
    "VISUALS",
    "Block",
    "Pages",
    "_changes",
    "_id",
    "_inventory",
    "_ownership",
    "_trace",
    "_validate",
    "replay",
]
