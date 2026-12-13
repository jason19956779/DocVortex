"""Detect continuation between already classified PDF page footnotes."""

from __future__ import annotations

import re
from typing import Any

from ..content.spans import inline_span_plain_text
from ..geometry import normalize_bbox
from ..schema import BlockType

_NOTE_MARKER = re.compile(r"^(?:[\d*†‡§¶]|\[|\(|[a-z][.)]\s)")
_SENTENCE_END = (".", "!", "?", "。", "！", "？", "…")


def link_page_footnotes(pages: list[dict[str, Any]]) -> None:
    """Compare the last note on one page with the first note on the next."""
    seen_notes_by_page: dict[int, list[dict[str, Any]]] = {}
    for page in pages:
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if type(page_idx) is not int or not isinstance(blocks, list):
            continue
        notes = [b for b in blocks if isinstance(b, dict) and b.get("type") == BlockType.PAGE_FOOTNOTE]
        previous_notes = seen_notes_by_page.get(page_idx - 1)
        if notes:
            seen_notes_by_page[page_idx] = notes
        if not notes or not previous_notes:
            continue
        lead, tail = previous_notes[-1], notes[0]
        if (
            tail.get("anchor")
            or tail.get("continues_from") is not None
            or not isinstance(lead.get("index"), int)
            or not isinstance(lead.get("content"), list)
            or not isinstance(tail.get("content"), list)
            or "_pdf_structure" in lead
            or "_pdf_structure" in tail
        ):
            continue
        a, b = normalize_bbox(lead.get("bbox")), normalize_bbox(tail.get("bbox"))
        if not a or not b or min(a[1], b[1]) < 0.72:
            continue
        if abs(a[0] - b[0]) > 0.02 or b[2] > a[2] + 0.04:
            continue
        start = inline_span_plain_text(lead["content"]).strip()
        end = inline_span_plain_text(tail["content"]).strip()
        if len(start) < 12 or start.rstrip("\u201d\u2019\"'").endswith(_SENTENCE_END):
            continue
        if not end[:1].islower() or _NOTE_MARKER.match(end):
            continue
        tail["continues_from"] = {"page_idx": page_idx - 1, "block_index": lead["index"]}
