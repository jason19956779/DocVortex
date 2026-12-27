"""Conservative layout repairs for repeated page furniture and figure panels."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from ..content.spans import inline_span_plain_text
from ..foundation._text import has_repeated_split_word
from ..geometry import calculate_overlap_area_in_bbox1_area_ratio as coverage
from ..geometry import normalize_bbox

Block = dict[str, Any]
_FIGURE_NUM = r"(?:(?:[A-Z]+|[0-9]+)[.\-\u2013])?\d+[a-z]?"
_FIGURE_LABEL = re.compile(
    rf"^(?:Extended Data |Supplementary )?Fig(?:ure)?\.?\s+{_FIGURE_NUM}(?:\s*[|:.]|\s+(?-i:[A-Z]))",
    re.I,
)
_STRICT_ATTACH_FIGURE_LABEL = re.compile(
    rf"^(?:Extended Data |Supplementary )?Fig(?:ure)?\.?\s+{_FIGURE_NUM}\s*[|:.]\s*\S",
    re.I,
)
_MARGIN = {"header", "footer", "page_number", "page_footnote", "aside_text"}
_VISUAL = {"image", "chart"}


def _text(block: Block) -> str:
    content = block.get("content")
    return (inline_span_plain_text(content) if isinstance(content, list) else str(content or "")).strip()


def _unanchored(block: Block) -> bool:
    return not block.get("anchor") and "_pdf_structure" not in block


def restore_running_heads(pages: list[dict[str, Any]]) -> None:
    """Require a recurring recto/verso pattern with independently classified headers."""
    groups = defaultdict(list)
    indices = {page["page_idx"] for page in pages}
    for page in pages:
        for block in page["blocks"]:
            if not isinstance(block, dict) or block.get("type") not in {"header", "paragraph_title", "text"}:
                continue
            box = normalize_bbox(block.get("bbox"))
            if box and 0 <= box[1] and box[3] <= 0.08 and _unanchored(block):
                text = " ".join(_text(block).casefold().split())
                if 0 < len(text) <= 80:
                    groups[text].append((page["page_idx"], block, box))
    for members in groups.values():
        positions = {i for i, _, _ in members}
        if len(positions) < 3:
            continue
        anchors = [(i, box) for i, block, box in members if block["type"] == "header"]
        alternating = len({i % 2 for i in positions}) == 1 and any(i + 1 in indices and i + 2 in positions for i in positions)
        every_page = sum(1 for i in positions if i + 1 in positions) >= 2 and len(anchors) >= 3
        if not (alternating or every_page):
            continue
        min_matches = 2 if alternating else 3
        for page_idx, block, box in members:
            if block["type"] == "header":
                continue
            matching = {i for i, a in anchors if i != page_idx and max(abs(x - y) for x, y in zip(a, box)) < 0.009}
            if len(matching) >= min_matches:
                block["type"] = "header"
                for key in ("level", "lines", "anchor", "continues_prev"):
                    block.pop(key, None)


def _materialized(visual: Block) -> bool:
    return any(
        child.get("type") == visual["type"] + "_body" and (child.get("image_base64") or child.get("image_path"))
        for child in visual["content"]
    )


def _numbered_caption(visual: Block) -> bool:
    return any(c.get("type") == visual["type"] + "_caption" and _FIGURE_LABEL.match(_text(c)) for c in visual["content"])


def remove_duplicate_crops(blocks: list[Block]) -> None:
    charts = [
        b
        for b in blocks
        if b.get("type") == "chart"
        and normalize_bbox(b.get("bbox"))
        and isinstance(b.get("content"), list)
        and _materialized(b)
        and _numbered_caption(b)
    ]
    if not charts:
        return
    for i in reversed(range(len(blocks))):
        image = blocks[i]
        children = image.get("content")
        if image.get("type") != "image" or not _unanchored(image) or not isinstance(children, list) or len(children) != 1:
            continue
        box = normalize_bbox(image.get("bbox"))
        if not box or children[0].get("type") != "image_body" or children[0].get("content"):
            continue
        for chart in charts:
            parent = chart["bbox"]
            if (
                abs(parent[1] - box[1]) < 0.006
                and abs(parent[0] - box[0]) < 0.01
                and abs(parent[2] - box[2]) < 0.01
                and coverage(box, parent) >= 0.98
                and parent[3] > box[3]
            ):
                del blocks[i]
                break


def _caption_piece(block: Block) -> bool:
    return bool(_unanchored(block) and normalize_bbox(block.get("bbox")) and _text(block))


def _starts_bold(block: Block) -> bool:
    content = block.get("content")
    return bool(isinstance(content, list) and content and "bold" in content[0].get("styles", []))


def _aligned_columns(left: Block, right: Block) -> bool:
    box, cur = left["bbox"], right["bbox"]
    return 0 <= cur[0] - box[2] <= 0.06 and abs(cur[1] - box[1]) <= 0.006


def _continues_across(left: Block, right: Block) -> bool:
    return _aligned_columns(left, right) and _text(right)[:1].islower()


def _caption_continues(left: Block, right: Block, *, same_caption_owner: bool = False) -> bool:
    if not _aligned_columns(left, right):
        return False
    start, end = _text(left), _text(right)
    return bool(
        _FIGURE_LABEL.match(start)
        and not start.endswith((".", "!", "?", "。", "！", "？"))
        and not _FIGURE_LABEL.match(end)
        and right["bbox"][3] <= left["bbox"][3] + 0.01
        and (
            end[:1].islower()
            or re.match(r"\d+\.\d+\s*[×x]", end)
            or has_repeated_split_word(start, end)
            or (
                same_caption_owner
                and start.endswith(":")
                and start.count("(") > start.count(")")
                and re.match(r"^[A-Z][^().!?]{0,80}\)", end)
            )
        )
    )


def _join_caption_columns(page_idx: int, left: Block, right: Block) -> None:
    """Join a numbered legend below one visual or two adjacent, aligned panels."""
    first, last = left["content"], right["content"]
    if len(first) < 2 or len(last) < 2 or not isinstance(left.get("index"), int):
        return
    if left is right:
        caption_type = left["type"] + "_caption"
        captions = [(idx, child) for idx, child in enumerate(first) if child.get("type") == caption_type]
        for (lead_index, lead), (_, tail) in zip(captions, captions[1:]):
            if lead.get("continues_from") or tail.get("continues_from"):
                continue
            if not _caption_piece(lead) or not _caption_piece(tail):
                continue
            if not (
                0 <= lead["bbox"][1] - left["bbox"][3] <= 0.03
                and 0 <= tail["bbox"][1] - left["bbox"][3] <= 0.03
            ):
                continue
            if _caption_continues(lead, tail, same_caption_owner=True):
                tail["continues_from"] = {
                    "page_idx": page_idx,
                    "block_index": left["index"],
                    "child_index": lead_index,
                }
        return

    lead_index = -1
    lead, tail = first[lead_index], last[-1]
    if lead.get("continues_from") or tail.get("continues_from"):
        return
    for parent, piece in ((left, lead), (right, tail)):
        if piece.get("type") != parent["type"] + "_caption" or not _caption_piece(piece):
            return
        if not 0 <= piece["bbox"][1] - parent["bbox"][3] <= 0.03:
            return
    a, b = left["bbox"], right["bbox"]
    if not (0 <= b[0] - a[2] <= 0.1 and abs(a[1] - b[1]) <= 0.01 and abs(a[3] - b[3]) <= 0.01):
        return
    if len(last) != 2 or last[0].get("type") != right["type"] + "_body":
        return
    if not _caption_continues(lead, tail, same_caption_owner=False):
        return
    tail["continues_from"] = {
        "page_idx": page_idx,
        "block_index": left["index"],
        "child_index": len(first) + lead_index,
    }


def _recover_caption_below_panels(page_idx: int, blocks: list[Block], i: int) -> bool:
    """Recover a caption misread as a visual note and an adjacent paragraph."""
    if i < 2:
        return False
    left_panel, right_panel, tail = blocks[i - 2 : i + 1]
    if tail.get("type") != "text" or not _caption_piece(tail) or tail.get("continues_from"):
        return False
    if not isinstance(tail.get("index"), int) or not isinstance(right_panel.get("index"), int):
        return False
    if any(panel.get("type") not in _VISUAL or not _unanchored(panel) for panel in (left_panel, right_panel)):
        return False
    left_box, right_box = normalize_bbox(left_panel.get("bbox")), normalize_bbox(right_panel.get("bbox"))
    children = right_panel.get("content")
    if not left_box or not right_box or not isinstance(children, list) or len(children) != 2:
        return False
    if not (0 <= right_box[0] - left_box[2] <= 0.06 and abs(left_box[1] - right_box[1]) <= 0.015):
        return False
    lead = children[-1]
    if lead.get("type") != right_panel["type"] + "_footnote" or not _caption_piece(lead):
        return False
    if lead.get("continues_from") or not _caption_continues(lead, tail):
        return False
    if not 0 <= lead["bbox"][1] - max(left_box[3], right_box[3]) <= 0.03:
        return False
    # The panel group must span the gutter and cover both caption columns.
    a, b = lead["bbox"], tail["bbox"]
    if not (
        left_box[0] <= (a[0] + a[2]) / 2 and right_box[2] >= (b[0] + b[2]) / 2 and left_box[2] <= b[0] and right_box[0] <= a[2]
    ):
        return False
    lead["type"] = right_panel["type"] + "_caption"
    children.append(
        {key: tail[key] for key in ("index", "bbox", "content")}
        | {
            "type": lead["type"],
            "continues_from": {"page_idx": page_idx, "block_index": right_panel["index"], "child_index": 1},
        }
    )
    return True


def _attach_caption(page_idx: int, visual: Block, lead: Block) -> bool:
    """Require a right-hand note already owned by this visual."""
    if visual.get("type") not in _VISUAL or not isinstance(visual.get("content"), list) or not _unanchored(visual):
        return False
    parent = normalize_bbox(visual.get("bbox"))
    box = lead["bbox"]
    children = visual["content"]
    if not parent or len(children) != 2 or not 0 <= box[1] - parent[3] <= 0.03:
        return False
    note = next((c for c in children if c.get("type") == visual["type"] + "_footnote"), None)
    if not note or not _unanchored(note) or not normalize_bbox(note.get("bbox")):
        return False
    if not _continues_across(lead, note) or _text(lead).endswith((".", "!", "?", "。", "！", "？")):
        return False
    right = note["bbox"]
    if parent[0] > box[0] + 0.02 or parent[2] < right[2] - 0.06 or right[3] > box[3] + 0.01:
        return False
    if not isinstance(visual.get("index"), int) or note.get("continues_from"):
        return False
    note_position = children.index(note)
    caption_type = visual["type"] + "_caption"
    note["type"] = caption_type
    note["continues_from"] = {"page_idx": page_idx, "block_index": visual["index"], "child_index": note_position}
    children.insert(note_position, {key: lead[key] for key in ("index", "bbox", "content")} | {"type": caption_type})
    return True


def repair_split_captions(page_idx: int, blocks: list[Block]) -> None:
    previous_visual = None
    for block in blocks:
        if (
            block.get("type") not in _VISUAL
            or not isinstance(block.get("content"), list)
            or not normalize_bbox(block.get("bbox"))
        ):
            previous_visual = None
            continue
        _join_caption_columns(page_idx, block, block)
        if previous_visual is not None:
            _join_caption_columns(page_idx, previous_visual, block)
        previous_visual = block

    for i in reversed(range(1, len(blocks))):
        if _recover_caption_below_panels(page_idx, blocks, i):
            del blocks[i]
            continue
        lead = blocks[i]
        if lead.get("type") not in {"text", "paragraph_title"}:
            continue
        if not _caption_piece(lead) or not _FIGURE_LABEL.match(_text(lead)) or not isinstance(lead.get("index"), int):
            continue
        previous = blocks[i - 1]
        if (
            i + 1 < len(blocks)
            and blocks[i + 1].get("type") == "text"
            and _caption_piece(blocks[i + 1])
            and _continues_across(lead, blocks[i + 1])
        ):
            continue
        if lead["type"] == "text" and _attach_caption(page_idx, previous, lead):
            del blocks[i]
            continue

        # A decomposed multi-panel figure has no single owner. Keep the legend as
        # standalone prose and join only a styled, panel-labelled page ending.
        if previous.get("type") != "text" or lead["bbox"][1] < 0.75 or not isinstance(lead["content"], list):
            continue
        end = len(blocks)
        while end > i + 1 and blocks[end - 1].get("type") in _MARGIN:
            end -= 1
        pieces = blocks[i:end]
        if len(pieces) < 3 or not all(
            p.get("type") == "text" and _caption_piece(p) and isinstance(p.get("index"), int) for p in pieces[1:]
        ):
            continue
        if not _continues_across(lead, pieces[-1]):
            continue
        if not _starts_bold(lead) and not (lead["type"] == "paragraph_title" and _starts_bold(pieces[1])):
            continue
        if any(
            abs(cur["bbox"][0] - lead["bbox"][0]) > 0.01 or not -0.003 <= cur["bbox"][1] - prev["bbox"][3] <= 0.006
            for prev, cur in zip(pieces[:-2], pieces[1:-1])
        ):
            continue
        if _text(pieces[-2]).endswith((".", "!", "?", "。", "！", "？")):
            continue
        upper_tail = bool(re.search(r"\([A-Z]\)", _text(pieces[-1])))
        lower_tail = bool(re.search(r"\([a-z]\)", _text(pieces[-1])))
        if not (upper_tail or lower_tail):
            continue
        joined_text = " ".join(_text(p) for p in pieces)
        has_upper_set = upper_tail and len(set(re.findall(r"\([A-Z]\)", joined_text))) >= 3
        has_lower_set = lower_tail and len(set(re.findall(r"\([a-z]\)", joined_text))) >= 3
        if not (has_upper_set or has_lower_set):
            continue
        if lead["type"] == "paragraph_title":
            lead["type"] = "text"
            lead.pop("level", None)
            for span in lead["content"]:
                if span.get("type") == "text" and not span.get("styles"):
                    span["styles"] = ["bold"]
        for piece in pieces:
            piece["_paragraph_boundary"] = True
            piece["_caption_fragment"] = True
        for prev, cur in zip(pieces, pieces[1:]):
            cur["continues_from"] = {"page_idx": page_idx, "block_index": prev["index"]}


def is_figure_page(blocks: list[Block]) -> bool:
    return all(b.get("type") in _MARGIN | _VISUAL for b in blocks) and any(
        b.get("type") in _VISUAL and isinstance(b.get("content"), list) and _numbered_caption(b) for b in blocks
    )


def remove_panel_label(blocks: list[Block]) -> None:
    """Only suppress a small interior label in a materialized panel on a multi-panel plate."""
    content = [b for b in blocks if b.get("type") not in _MARGIN]
    if len(content) < 3 or any(b.get("type") not in _VISUAL for b in content[:-2]):
        return
    title, panel = content[-2:]
    if title.get("type") != "paragraph_title" or not _unanchored(title) or not 0 < len(_text(title)) <= 40:
        return
    if (
        panel.get("type") not in _VISUAL
        or not isinstance(panel.get("content"), list)
        or not _materialized(panel)
        or not _numbered_caption(panel)
    ):
        return
    box, outer = normalize_bbox(title.get("bbox")), normalize_bbox(panel.get("bbox"))
    if (
        box
        and outer
        and outer[3] - outer[1] < 0.6
        and box[2] - box[0] < 0.15
        and box[3] - box[1] < 0.025
        and outer[0] + 0.03 < box[0] < box[2] < outer[2] - 0.03
        and outer[1] + 0.03 < box[1] < box[3] < outer[3] - 0.03
    ):
        blocks.remove(title)


def _attach_side_table_captions(blocks: list[Block]) -> None:
    """Recover a numbered side legend occupying the height of an uncaptioned table."""
    for i in reversed(range(1, len(blocks))):
        table, note = blocks[i - 1 : i + 1]
        if table.get("type") != "table" or note.get("type") != "text":
            continue
        children = table.get("content")
        if not isinstance(children, list) or len(children) != 1 or children[0].get("type") != "table_body":
            continue
        if not isinstance(note.get("index"), int) or not _caption_piece(note) or note.get("continues_from"):
            continue
        a, b = normalize_bbox(table.get("bbox")), note["bbox"]
        if not a or not (0 <= b[0] - a[2] <= 0.015 and abs(a[1] - b[1]) <= 0.01 and abs(a[3] - b[3]) <= 0.015):
            continue
        if b[2] - b[0] > a[2] - a[0] or not re.match(r"^Table\s+\d+[a-z]?\s*[:|]\s*\S", _text(note), re.IGNORECASE):
            continue
        children.append({key: note[key] for key in ("index", "bbox", "content")} | {"type": "table_caption"})
        del blocks[i]


def _attach_uncaptioned_visual_captions(blocks: list[Block]) -> None:
    """Attach standalone strict-labeled captions below a uniquely matching uncaptioned visual."""
    for vis in blocks:
        if vis.get("type") not in _VISUAL or not _unanchored(vis):
            continue
        children = vis.get("content")
        vbox = normalize_bbox(vis.get("bbox"))
        if not isinstance(children, list) or len(children) != 2 or not vbox:
            continue
        body_type = vis["type"] + "_body"
        note_type = vis["type"] + "_footnote"
        if not any(c.get("type") == body_type for c in children):
            continue
        note = next((c for c in children if c.get("type") == note_type), None)
        if not note or not _unanchored(note) or note.get("continues_from"):
            continue
        cbox = normalize_bbox(note.get("bbox"))
        if not cbox or not _STRICT_ATTACH_FIGURE_LABEL.match(_text(note)):
            continue
        if (
            0.0 <= cbox[1] - vbox[3] <= 0.04
            and cbox[0] >= vbox[0] - 0.025
            and cbox[2] <= vbox[2] + 0.025
        ):
            note["type"] = vis["type"] + "_caption"

    for i in reversed(range(len(blocks))):
        cap = blocks[i]
        if (
            cap.get("type") != "text"
            or not _caption_piece(cap)
            or cap.get("continues_from")
            or cap.get("continues_prev")
            or not isinstance(cap.get("index"), int)
        ):
            continue
        if not _STRICT_ATTACH_FIGURE_LABEL.match(_text(cap)):
            continue
        cbox = cap["bbox"]
        eligible: list[tuple[Block, tuple[float, float, float, float]]] = []
        for vis in blocks:
            if vis is cap or vis.get("type") not in _VISUAL or not _unanchored(vis):
                continue
            children = vis.get("content")
            if not isinstance(children, list) or len(children) != 1 or children[0].get("type") != vis["type"] + "_body":
                continue
            vbox = normalize_bbox(vis.get("bbox"))
            if not vbox:
                continue
            if (
                0.0 <= cbox[1] - vbox[3] <= 0.04
                and cbox[0] >= vbox[0] - 0.025
                and cbox[2] <= vbox[2] + 0.025
            ):
                eligible.append((vis, vbox))
        if len(eligible) != 1:
            continue
        owner, vbox = eligible[0]
        if any(
            other is not cap
            and other is not owner
            and other.get("type") == "text"
            and _caption_piece(other)
            and other["bbox"][2] <= vbox[2] + 0.025
            and _caption_continues(cap, other)
            for other in blocks
        ):
            continue
        blocked = False
        for other in blocks:
            if other is owner or other is cap:
                continue
            obox = normalize_bbox(other.get("bbox"))
            if not obox:
                continue
            if (
                min(obox[2], cbox[2]) > max(obox[0], cbox[0])
                and obox[1] < cbox[1] - 0.002
                and obox[3] > vbox[3] + 0.002
            ):
                blocked = True
                break
        if blocked:
            continue
        attached = {key: cap[key] for key in ("index", "bbox", "content")} | {"type": owner["type"] + "_caption"}
        owner["content"].append(attached)
        del blocks[i]


def repair_pdf_layout(pages: list[dict[str, Any]]) -> set[int]:
    eligible = [page for page in pages if not any("_pdf_structure" in b for b in page["blocks"])]
    restore_running_heads(eligible)
    figure_pages = set()
    for page in eligible:
        blocks = page["blocks"]
        _attach_side_table_captions(blocks)
        if not any(b.get("type") in _VISUAL for b in blocks):
            continue
        remove_duplicate_crops(blocks)
        repair_split_captions(page["page_idx"], blocks)
        _attach_uncaptioned_visual_captions(blocks)
        remove_panel_label(blocks)
        if is_figure_page(blocks):
            figure_pages.add(page["page_idx"])
    return figure_pages
