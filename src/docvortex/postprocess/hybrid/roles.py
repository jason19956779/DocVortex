"""Document-level line-pitch profiling and split-caption ownership resolution."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from copy import deepcopy
from statistics import median

from ...content.spans import inline_span_plain_text
from ...geometry import normalize_bbox
from ..pages import PAGE_INFO_LIST_ADAPTER, _remove_private_block_metadata
from ..pdf_figures import (
    _join_caption_columns,
    is_figure_page,
    remove_duplicate_crops,
    remove_panel_label,
    restore_running_heads,
)
from .views import VISUALS, Block, Pages, _changes, _id, _inventory, _trace, _validate, replay

LABEL = re.compile(
    r"\b(?:(?:Extended Data|Supplementary) )?(Fig(?:ure)?\.?|Table)\s+(?:[A-Z]\.)?\d+[a-z]?\s*[:|]\s*(?=\S)",
    re.IGNORECASE,
)
NOTE_HEADING = re.compile(r"^Fig(?:ure)?\.?\s+\d+[a-z]?\s+[A-Z]")


def _text(block: Block) -> str:
    return inline_span_plain_text(block.get("content") or []).strip()


def _free(block: Block) -> bool:
    return (
        bool(normalize_bbox(block.get("bbox")))
        and not any(
            block.get(k) for k in ("anchor", "continues_from", "continues_prev", "_paragraph_boundary", "_caption_fragment")
        )
        and block.get("_reference_start") is None
    )


def _pitch(block: Block) -> float | None:
    lines = [normalize_bbox(line.get("bbox")) for line in block.get("lines") or []]
    if len(lines) < 3 or not all(lines):
        return None
    steps = [b[1] - a[1] for a, b in itertools.pairwise(lines)]
    return round(median(steps), 6) if min(steps) > 0 and max(steps) <= 1.5 * min(steps) else None


def _profile(pages: Pages) -> Block:
    # One vote per page for full documents; short (<3 page) slices fall back to available qualifying blocks.
    samples: dict[str, float] = {}
    all_pitches: list[float] = []
    for page in pages:
        pitches = [
            p
            for b in page["blocks"]
            if b["type"] == "text" and len(b.get("lines") or []) >= 4 and not LABEL.match(_text(b)) and (p := _pitch(b))
        ]
        all_pitches.extend(pitches)
        if len(pitches) >= 2:
            samples[str(page["page_idx"])] = median(pitches)
    if len(samples) >= 3:
        body_pitch: float | None = median(samples.values())
    elif len(pages) < 3:
        if samples:
            body_pitch = median(samples.values())
        elif len(all_pitches) >= 2:
            body_pitch = median(all_pitches)
        else:
            body_pitch = None
    else:
        body_pitch = None
    return {"page_pitch": samples, "body_pitch": body_pitch}


def _inside(block: Block, visual: Block) -> bool:
    box, outer = normalize_bbox(block.get("bbox")), normalize_bbox(visual.get("bbox"))
    return bool(
        block["type"] in {"text", "paragraph_title"}
        and _free(block)
        and box
        and outer
        and outer[0] < box[0] < box[2] < outer[2]
        and outer[1] < box[1] < box[3] < outer[3]
    )


def _side(table: Block, note: Block) -> bool:
    a, b = table["bbox"], note["bbox"]
    gap = max(b[0] - a[2], a[0] - b[2])
    return (
        len(table["content"]) == 1
        and table["content"][0]["type"] == "table_body"
        and 0 <= gap <= 0.015
        and abs(a[1] - b[1]) <= 0.01
        and abs(a[3] - b[3]) <= 0.015
        and b[2] - b[0] <= a[2] - a[0]
        and b[3] - b[1] >= 0.04
    )


def _pair(left: Block, right: Block, outer: list[float], pitch: float | None) -> str:
    a, b = left["bbox"], right["bbox"]
    lead, tail = _text(left), _text(right)
    numbered = LABEL.match(lead) and len(LABEL.findall(lead)) == 1
    if left["type"].endswith("_footnote") and NOTE_HEADING.match(lead) and not LABEL.search(lead):
        numbered = True
    if not numbered or lead.lower().startswith("table") or LABEL.search(tail):
        return "label_conflict"
    if lead.endswith((".", "!", "?", "。", "！", "？")) or not tail[:1].islower():
        return "sentence_boundary"
    if not (
        0 <= b[0] - a[2] <= 0.05
        and abs(a[1] - b[1]) <= 0.005
        and b[3] <= a[3] + 0.01
        and all(0 <= box[1] - outer[3] <= 0.03 and outer[0] <= (box[0] + box[2]) / 2 <= outer[2] for box in (a, b))
    ):
        return "alignment"
    # A free right column could be ordinary prose. Require independent type evidence.
    if right["type"] == "text":
        step = _pitch(right)
        if not pitch or not step or step > 0.96 * pitch:
            return "no_compact_tail"
        if left["type"] == "text":
            first = _pitch(left)
            if not first or abs(first - step) > 0.1 * step or "bold" not in (left["content"][0].get("styles") or []):
                return "style_conflict"
            if not re.search(r"\b(and|or|the|of|with|to|in|for)$", lead, re.IGNORECASE):
                return "weak_boundary"
    return "aligned_split"


def _candidate(blocks: list[Block], i: int, j: int, pitch: float | None) -> Block:
    visual, subject = blocks[j], blocks[i]
    result: Block = {"owner": visual["index"], "pieces": [subject["index"]], "reason": "incompatible"}
    if not _free(visual) or not _free(subject) or not _text(subject):
        return result
    between = blocks[min(i, j) + 1 : max(i, j)]
    label = LABEL.match(_text(subject))
    if visual["type"] == "table":
        if (
            label
            and label[1].lower() == "table"
            and not between
            and len(LABEL.findall(_text(subject))) == 1
            and _side(visual, subject)
        ):
            result["reason"] = "numbered_side"
        return result
    if j >= i or (label and label[1].lower() == "table"):
        return result
    if between and not (
        all(_inside(b, visual) for b in between)
        and any(c["type"].endswith("_body") and (c.get("image_path") or c.get("image_base64")) for c in visual["content"])
    ):
        return {**result, "reason": "intervening_block"}
    children = visual["content"]
    notes = [c for c in children if c["type"].endswith("_footnote")]
    outer = list(visual["bbox"])
    if len(children) == 2 and len(notes) == 1 and _free(notes[0]) and any(c["type"].endswith("_body") for c in children):
        note = notes[0]
        left, right = (subject, note) if label else (note, subject)
        result["note_position"] = children.index(note)
        result["note_first"] = not bool(label)
        if not label and j and blocks[j - 1]["type"] in {"image", "chart"}:
            panel = blocks[j - 1]
            if _free(panel) and len(panel["content"]) == 1 and panel["content"][0]["type"].endswith("_body"):
                box = panel["bbox"]
                if 0 <= outer[0] - box[2] <= 0.06 and abs(outer[1] - box[1]) <= 0.015 and abs(outer[3] - box[3]) <= 0.03:
                    outer[0] = box[0]
                    outer[3] = max(outer[3], box[3])
                    result["left_panel"] = panel["index"]
    elif len(children) == 1 and children[0]["type"].endswith("_body") and label and i + 1 < len(blocks):
        left, right = subject, blocks[i + 1]
        if right["type"] != "text" or not _free(right):
            return result
        result["pieces"].append(right["index"])
    else:
        return result
    return {**result, "reason": _pair(left, right, outer, pitch), "pitches": [_pitch(left), _pitch(right)]}


def _decide(page: Block, pitch: float | None) -> list[Block]:
    blocks = page["blocks"]
    decisions: list[Block] = []
    for i, b in enumerate(blocks):
        if b["type"] != "text":
            continue
        choices = [
            _candidate(blocks, i, j, pitch)
            for j in range(max(0, i - 5), min(len(blocks), i + 2))
            if blocks[j]["type"] in VISUALS
        ]
        viable = [c for c in choices if c["reason"] in {"numbered_side", "aligned_split"}]
        decisions.append(
            {
                "source": b["index"],
                "options": choices,
                "selected": viable[0] if len(viable) == 1 else None,
                "status": "ambiguous" if len(viable) > 1 else "caption" if viable else "retain",
            }
        )
    # All indices are unique within this page. Count even the alternatives in a tie.
    claims: Counter[int] = Counter()
    for d in decisions:
        for option in d["options"]:
            if option["reason"] in {"numbered_side", "aligned_split"}:
                claims.update([option["owner"], *option["pieces"]])
                if "left_panel" in option:
                    claims[option["left_panel"]] += 1
    by_source = {d["source"]: d for d in decisions}
    for d in decisions:
        c = d["selected"]
        if c and (
            claims[c["owner"]] > 1
            or ("left_panel" in c and claims[c["left_panel"]] > 1)
            or any(claims[n] > 1 for n in c["pieces"])
        ):
            d.update(status="ambiguous", selected=None)
        if c:
            for piece in c["pieces"][1:]:
                by_source[piece].update(status="caption_tail" if d["selected"] else "ambiguous", lead=d["source"])
    return decisions


def _project(page: Block, decisions: list[Block]) -> list[Block]:
    # Scratch projection only. Retain the original boxes and all enclosed content.
    idx = page["page_idx"]
    by_id = {b["index"]: b for b in page["blocks"]}
    chains: list[Block] = []
    for decision in decisions:
        if decision["status"] == "ambiguous":
            # Use a two-way barrier in the scratch traversal only.
            by_id[decision["source"]]["_caption_fragment"] = True
        c = decision["selected"]
        if not c:
            continue
        parent = by_id[c["owner"]]
        children = parent["content"]
        parts = [by_id.pop(n) for n in c["pieces"]]
        sources = [_id(idx, b) for b in parts]
        pos = c.get("note_position", len(children))
        if "note_position" in c:
            at = 0 if c["note_first"] else 1
            parts.insert(at, children.pop(pos))
            sources.insert(at, f"{_id(idx, parent)}/{pos}")
        for k, part in enumerate(parts):
            part["type"] = parent["type"] + "_caption"
            if k:
                part["continues_from"] = {"page_idx": idx, "block_index": parent["index"], "child_index": pos + k - 1}
            children.insert(pos + k, part)
        chains.append(
            {
                "owner": _id(idx, parent),
                "sources": sources,
                "boxes": [p["bbox"] for p in parts],
                "links": [p.get("continues_from") for p in parts],
            }
        )
    page["blocks"] = list(by_id.values())
    return chains


def compare(raw: Pages) -> Block:
    """Compare baseline vs. role-projected caption ownership and body links on pre-repair pages."""
    _validate(raw)
    profile = _profile(raw)
    pages = deepcopy(raw)
    restore_running_heads(pages)
    decisions: dict[str, list[Block]] = {}
    chains: list[Block] = []
    figures: set[int] = set()
    alerts: list[Block] = []
    for page in pages:
        idx = page["page_idx"]
        remove_duplicate_crops(page["blocks"])
        previous = None
        for b in page["blocks"]:
            # Keep the baseline linker for fragments already classified as captions.
            if b["type"] in {"image", "chart"} and normalize_bbox(b.get("bbox")):
                _join_caption_columns(idx, b, b)
                if previous is not None:
                    _join_caption_columns(idx, previous, b)
                previous = b
            else:
                previous = None
            if b["type"] in VISUALS:
                for pos, c in enumerate(b["content"]):
                    if c["type"].endswith("_caption") and len(LABEL.findall(_text(c))) > 1:
                        alerts.append({"source": f"{_id(idx, b)}/{pos}", "reason": "multiple_labels"})
        choices = _decide(page, profile["body_pitch"])
        decisions[str(idx)] = choices
        chains.extend(_project(page, choices))
        remove_panel_label(page["blocks"])
        if is_figure_page(page["blocks"]):
            figures.add(idx)
    body = _trace(pages, figures, filtered=True)
    for page in pages:
        for block in page["blocks"]:
            _remove_private_block_metadata(block)
    PAGE_INFO_LIST_ADAPTER.validate_python(pages)
    baseline = replay(raw)
    actual = {s: c["owner"] for c in chains for s in c["sources"] if s.count("/") == 1}
    expected = {t["source"]: t["owner"] for t in baseline["ownership_trials"]}
    baseline["roles"] = {
        "profile": profile,
        "inventory": _inventory(pages),
        "decisions": decisions,
        "chains": chains,
        "alerts": alerts,
        "body": body,
        "changed_links": _changes(baseline["filtered"], body),
        "changes": {
            k: {"current": expected.get(k), "proposed": actual.get(k)}
            for k in sorted(actual.keys() | expected.keys())
            if actual.get(k) != expected.get(k)
        },
    }
    return baseline


__all__ = [
    "LABEL",
    "NOTE_HEADING",
    "_candidate",
    "_decide",
    "_free",
    "_inside",
    "_pair",
    "_pitch",
    "_profile",
    "_project",
    "_side",
    "_text",
    "compare",
]
