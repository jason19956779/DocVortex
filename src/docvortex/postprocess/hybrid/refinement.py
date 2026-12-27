"""Deterministic zero-ML refinement passes for Hybrid PDF MiddleJson projection."""

from __future__ import annotations

import base64
import hashlib
import html
import os
import re
import unicodedata
from collections.abc import Collection, Mapping
from statistics import median
from typing import Any

Block = dict[str, Any]
Box = tuple[float, float, float, float]

_FURNITURE = frozenset({"header", "footer", "page_number"})
_AUTHOR_YEAR_RE = re.compile(r"^[^\W\d_][^()]{1,135},[^()]{1,135}\((?:18|19|20)\d{2}[a-z]?\)\.?\s+\S.{20}")
_THANKS_RE = re.compile(r"^acknowledg(?:e)?ments?\s*[—:–.-]\s*\S.{30}", re.I)

_PM_DOT_RE = re.compile(
    r"(?P<val>\d*\.?\d+)"
    r"(?P<mid>\s*\(\s*(?:<eq>)?\s*(?:\\pm|±)\s*(?:</eq>)?\s*)"
    r"(?P<sd>\.\d+(?:\.\d+)?)"
    r"(?P<tail>\s*\))"
)
_APOS_RE = re.compile(r"(?P<left>[A-Za-z]+)(?P<apos>&#x27;|&#39;|&apos;|'|’)(?P<right>[A-Za-z]+)")
_CURLY_APOS = "\u2019"
_ASCII_APOS_HTML = "&#x27;"

_TAB_RUN_RE = re.compile(r"[ \t]*\t[ \t]*")
_NEWLINE_RUN_RE = re.compile(r"[ \t]*[\r\n]+[ \t]*")
_HEADER_FOOTER_TYPES = frozenset({"header", "footer"})
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_ALNUM_RE = re.compile(r"[^0-9A-Za-z]+")
_FORCE_BOLD_FLAG = 1 << 18

_TAB_BLOCK_TYPES = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "header",
        "footer",
        "page_footnote",
        "ref_text",
        "list",
        "image_caption",
        "table_caption",
        "table_footnote",
    }
)
_TAB_SKIP_TYPES = frozenset({"code", "equation", "equation_inline", "table_body"})
_BOLD_BLOCK_TYPES = frozenset(
    {
        "text",
        "ref_text",
        "list",
        "page_footnote",
        "image_caption",
        "table_caption",
        "table_footnote",
    }
)
_BOLD_OR_MEDIUM_FONT_RE = re.compile(
    r"(?:bold|black|heavy|semibold|demibold|demi|extrabold|ultrabold|strong|medium|medi"
    r"|[-_](?:bd|b|md|sb|eb|xb|hv|blk|tb|600|700|800|900)(?:\b|[0-9])"
    r"|(?<=[a-z])(?:Bd|Md|Sb|Hv|Blk|TB)(?:\b|[A-Z0-9]))",
    re.I,
)
_EXPLICIT_REGULAR_FONT_RE = re.compile(
    r"(?:^|[-_,])(?:regular|roman|book|normal|plain|light|thin)(?:$|[-_,0-9])"
    r"|^(?:Times-Roman|TimesNewRoman(?:PSMT)?|ArialMT|Helvetica|Calibri|Cambria|Georgia|Verdana|Garamond|Palatino)$",
    re.I,
)

_OP_CALL_RE = re.compile(r"(?P<prefix>=|\\\}\})\s*\\(?:mathrm|text)\s*\{(?P<name>[A-Z]{2,}|[A-Z][a-z]+-[0-9]+)\}(?=\s*\()")
_ASSIGN_PLAIN_RE = re.compile(r"([𝐴-𝑍])([0-9])([𝐴-𝑍]) *= *([0-9]+)")
_ASSIGN_FINAL_RE = re.compile(r"([A-Z])_\{([A-Z])\}\^\{([0-9])\} *= *([0-9]+)([.]?)")
_DEC_LEFT_RE = re.compile(r"([A-Za-z])(?:_\{([A-Za-z0-9]+)\})? *= *([0-9]+)")
_DEC_RIGHT_RE = re.compile(r" *(\.[0-9]+)(mm|cm|km|m|ms|s|kg|mg|g|Hz|kHz|MHz|V|mV|W|kW)(?= [A-Za-z])")

_STAT_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_STAT_TEST = rf"Fs?\([0-9]+,[0-9]+\) *[=<>] *{_STAT_NUMBER}"
_STAT_PROB = rf"ps? *[=<>] *{_STAT_NUMBER}"
_STAT_EFFECT = rf"\\eta\^(?:2|\{{2\}})s? *[=<>] *{_STAT_NUMBER}"
_STAT_SEP = r", *(?:\\;|\\ |\\quad +)? *"
_STAT_GROUP_RE = re.compile(rf"({_STAT_TEST}){_STAT_SEP}({_STAT_PROB})(?:{_STAT_SEP}({_STAT_EFFECT}))?(\.?)")
_STAT_DESC_RE = re.compile(rf"(M_\{{[a-z]+\}} *= *{_STAT_NUMBER}, )SD( *= *{_STAT_NUMBER}\)?)")


def _plain(block: Block) -> str:
    spans = block.get("content", [])
    if not spans or not all(isinstance(s, dict) and s.get("type") == "text" for s in spans):
        return ""
    return " ".join("".join(str(s["content"]) for s in spans).split())


def _aligned(a: Block, b: Block) -> bool:
    x, _, right, y = a["bbox"]
    left, top, end, _ = b["bbox"]
    return abs(x - left) <= 0.03 and abs(right - end) <= 0.04 and -0.006 <= top - y <= 0.06


def _compact(text: str) -> str:
    return "".join(text.split())


def _inside(a: Box, b: Box) -> bool:
    return b[0] <= a[0] and b[1] <= a[1] and b[2] >= a[2] and b[3] >= a[3]


def _resolve_local_page(
    pdf_document: Any | None,
    phys_idx: int,
    local_idx_by_page_idx: Mapping[int, int] | None,
) -> tuple[int, Any] | None:
    if pdf_document is None:
        return None
    if local_idx_by_page_idx is not None:
        local_idx = local_idx_by_page_idx.get(phys_idx)
        if local_idx is None:
            return None
    else:
        local_idx = phys_idx
    if local_idx < 0 or local_idx >= pdf_document.page_count:
        return None
    return local_idx, pdf_document[local_idx]


def _visible_in(chars: list[dict[str, Any]], box: Box) -> list[dict[str, Any]]:
    left, top, right, bottom = box
    visible: list[dict[str, Any]] = []
    for c in chars:
        x, y, r, b = (float(v) for v in c["bbox"])
        if not (left <= (x + r) / 2.0 <= right and top <= (y + b) / 2.0 <= bottom) or not str(c["char"]).strip():
            continue
        if c.get("text_render_mode") in (3, 7) or c.get("text_is_visible") is False:
            continue
        visible.append(c)
    return visible


def _lines_in(chars: list[dict[str, Any]], box: Box) -> list[list[dict[str, Any]]]:
    visible = _visible_in(chars, box)
    if any(
        not c.get("origin") or c.get("rotation") or c.get("writing_angle") or float(c["bbox"][3]) <= float(c["bbox"][1])
        for c in visible
    ):
        return []
    groups: list[list[dict[str, Any]]] = []
    for c in sorted(visible, key=lambda v: float(v["origin"][1])):
        if not groups or float(c["origin"][1]) - float(groups[-1][0]["origin"][1]) > 1.0:
            groups.append([])
        groups[-1].append(c)
    return [sorted(group, key=lambda c: float(c["bbox"][0])) for group in groups]


def _native_table_stream(page: Any, bbox: list[float] | tuple[float, ...]) -> str:
    width, height = page.size
    x0, y0, x1, y1 = (float(v) for v in bbox)
    left, top, right, bottom = x0 * width, y0 * height, x1 * width, y1 * height
    parts: list[str] = []
    prev_box: tuple[float, float, float, float] | None = None
    saw_space = False
    for ch in page.get_chars():
        text = str(ch.get("char") or "")
        if not text:
            continue
        if text.isspace():
            saw_space = True
            continue
        if ch.get("text_render_mode") in (3, 7) or ch.get("text_is_visible") is False:
            continue
        if ch.get("rotation") or ch.get("writing_angle") or ch.get("is_generated"):
            continue
        bx0, by0, bx1, by1 = (float(v) for v in ch["bbox"])
        if not (left <= (bx0 + bx1) / 2.0 <= right and top <= (by0 + by1) / 2.0 <= bottom):
            continue
        if prev_box is not None:
            ref_h = max(1.0, by1 - by0, prev_box[3] - prev_box[1])
            line_break = abs((by0 + by1) / 2.0 - (prev_box[1] + prev_box[3]) / 2.0) > 0.5 * ref_h
            wide_gap = (bx0 - prev_box[2]) > 0.35 * ref_h
            if line_break or wide_gap or (saw_space and (bx0 - prev_box[2]) > 0.15 * ref_h):
                parts.append(" ")
        parts.append(text)
        prev_box = (bx0, by0, bx1, by1)
        saw_space = False
    return "".join(parts)


# 1. Trailing bibliography role recovery
def recover_trailing_references(pages: list[Block]) -> list[dict[str, Any]]:
    """Relabel misclassified bibliography blocks on the trailing page of a full document."""
    if len(pages) < 2:
        return []
    prev, page = pages[-2:]
    blocks = page["blocks"]
    if prev["page_idx"] + 1 != page["page_idx"] or any(b["type"] not in _FURNITURE for b in blocks):
        return []
    body = [b for b in prev["blocks"] if b["type"] not in _FURNITURE]
    if len(body) < 3 or any(b["type"] != "ref_text" for b in body[-3:]):
        return []
    repeated = {_plain(b).casefold() for p in pages[:-1] for b in p["blocks"] if b["type"] == "header"}

    def eligible(b: Block) -> bool:
        if b["type"] != "header" or not b.get("bbox"):
            return False
        x, y, end, bottom = b["bbox"]
        return 0.06 <= y < bottom <= 0.94 and end - x >= 0.26 and _plain(b).casefold() not in repeated

    refs = [i for i, b in enumerate(blocks) if eligible(b) and _AUTHOR_YEAR_RE.match(_plain(b))]
    if len(refs) < 3 or refs[-1] - refs[0] + 1 != len(refs):
        return []
    columns = [[refs[0]]]
    for i in refs[1:]:
        if _aligned(blocks[i - 1], blocks[i]):
            columns[-1].append(i)
        elif blocks[i]["bbox"][0] >= blocks[i - 1]["bbox"][2] and len(columns) == 1:
            columns.append([i])
        else:
            return []
    if any(len(col) < 3 or blocks[col[-1]]["bbox"][3] - blocks[col[0]]["bbox"][1] < 0.12 for col in columns):
        return []

    decisions: list[dict[str, Any]] = []

    def apply(i: int, role: str, reason: str) -> None:
        b = blocks[i]
        decisions.append({"page": page["page_idx"], "index": b["index"], "before": b["type"], "after": role, "reason": reason})
        b["type"] = role

    first = refs[0] - 1
    if first >= 0 and eligible(blocks[first]) and _aligned(blocks[first], blocks[first + 1]):
        tail = _plain(blocks[first])
        previous_box = body[-1].get("bbox")
        if (
            previous_box
            and previous_box[3] >= 0.80
            and blocks[first]["bbox"][1] <= 0.16
            and re.search(r"\w$", _plain(body[-1]))
            and tail[:1].islower()
            and re.search(r"\d+\s*[-–]\s*\d+\.?$", tail)
        ):
            apply(first, "ref_text", "continued citation")
            blocks[first]["continues_prev"] = True
    for i in refs:
        apply(i, "ref_text", "aligned author-year citation")
    last = refs[-1] + 1
    if (
        last < len(blocks)
        and eligible(blocks[last])
        and _aligned(blocks[last - 1], blocks[last])
        and _THANKS_RE.match(_plain(blocks[last]))
    ):
        apply(last, "text", "acknowledgment with prose")
    return decisions


# 2. Geometry repairs (author joins, figure-grid grouping, column split, terminal marks)
def _restore_column(markup: str, chars: list[dict[str, Any]], box: Box) -> str:
    rows = re.findall(r"<tr>((?:<td>[^<]*</td>)+)</tr>", markup)
    if len(rows) < 6 or markup != "<table><tbody>" + "".join(f"<tr>{r}</tr>" for r in rows) + "</tbody></table>":
        return markup
    cells = [re.findall(r"<td>([^<]*)</td>", r) for r in rows]
    width = len(cells[0])
    if width < 3 or any(len(row) != width or not all(row) for row in cells):
        return markup
    if not all(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)*%?", v) for row in cells[1:] for v in row[1:]):
        return markup
    lines = _lines_in(chars, box)
    if len(lines) != len(rows) or not all(lines):
        return markup
    height = median(float(c["bbox"][3]) - float(c["bbox"][1]) for line in lines for c in line)
    lefts: list[float] = []
    rights: list[float] = []
    output: list[list[str]] = []
    for i, (line, row) in enumerate(zip(lines, cells, strict=True)):
        text = html.unescape(row[0])
        length = len(_compact(text))
        if "".join(str(c["char"]) for c in line) != _compact(html.unescape("".join(row))) or length >= len(line):
            return markup
        if any(len(str(c["char"])) != 1 for c in line):
            return markup
        gaps = [k for k in range(1, length) if float(line[k]["bbox"][0]) - float(line[k - 1]["bbox"][2]) > 1.5 * height]
        if len(gaps) > 1 or (i == 0 and not gaps):
            return markup
        if gaps:
            split = gaps[0]
            cuts = [m for m in re.finditer(r"\s+", text) if len(_compact(text[: m.start()])) == split]
            if len(cuts) != 1:
                return markup
            a, b = text[: cuts[0].start()], text[cuts[0].end() :]
            if not a or not b or not a[0].isalpha() or not b[0].isalpha():
                return markup
            lefts.append(float(line[0]["bbox"][0]))
        else:
            a, b = "", text
        rights.append(float(line[gaps[0] if gaps else 0]["bbox"][0]))
        output.append([html.escape(a, quote=False), html.escape(b, quote=False), *row[1:]])
    if len(lefts) < 4 or len(lines) - len(lefts) < 2 or any(max(xs) - min(xs) > 0.5 * height for xs in (lefts, rights)):
        return markup
    return "<table><tbody>" + "".join("<tr><td>" + "</td><td>".join(row) + "</td></tr>" for row in output) + "</tbody></table>"


def _join_authors(blocks: list[Block]) -> list[int]:
    author = r"[^\W\d_][^\d,]{1,38},\s+[A-Z]\."
    context = sum(bool(re.match(author + r".{0,100}\b(?:19|20)\d{2}\s", _plain(b))) for b in blocks if b["type"] == "text")
    if context < 3:
        return []
    pairs: list[Block] = []
    for a, b in zip(blocks, blocks[1:], strict=False):
        if any(
            v["type"] != "text" or not v.get("bbox") or v.get("continues_from") or v.get("continues_prev") or v.get("anchor")
            for v in (a, b)
        ):
            continue
        if not re.fullmatch(author + r"[^0-9:;!?]{0,96}", _plain(a)) or not re.match(r"^(19|20)\d{2}\s+\S.{22}", _plain(b)):
            continue
        x, y, r, end = a["bbox"]
        left, top, right, _ = b["bbox"]
        if abs(x - left) < 0.01 and -0.004 <= top - end <= 0.005 and end - y <= 0.04 and r <= right + 0.03:
            pairs.append(b)
    if len(pairs) < 2:
        return []
    for b in pairs:
        b["continues_prev"] = True
    return [b["index"] for b in pairs]


def _separated_operator(line: list[dict[str, Any]], number: str) -> bool:
    if len(line) < len(number) + 3:
        return False
    left, op, digit = (line[k]["bbox"] for k in range(-len(number) - 3, -len(number)))
    width = float(digit[2]) - float(digit[0])
    return width > 0 and float(op[2]) - float(op[0]) > 1.35 * width and min(
        float(op[0]) - float(left[2]), float(digit[0]) - float(op[2])
    ) > 0.2 * width


def _repair_marks(block: Block, lines: list[list[dict[str, Any]]], next_block: Block | None) -> list[str]:
    changes: list[str] = []
    spans = block["content"]
    source = ["".join(str(c["char"]) for c in line) for line in lines]
    for i, span in enumerate(spans):
        if span["type"] != "equation_inline":
            continue
        text = span["content"]
        hit = re.search(r"(?<![\d.])(\d+\.\d+)\.?$", text)
        if not hit:
            continue
        number = hit[1]
        if sum(s.count(number) for s in source) != 1:
            continue
        if (
            i == len(spans) - 1
            and next_block
            and next_block.get("continues_prev")
            and next_block["type"] == "text"
            and next_block["content"]
            and next_block["content"][0]["type"] == "equation_inline"
            and re.match(r"^[pP]\s*[=<>]", next_block["content"][0]["content"])
            and (
                re.search(r"(?<![\d.])" + re.escape(number) + r",$", source[-1])
                or (
                    (match := re.search(r"(\(\d+,\d+\))=" + re.escape(number) + r"\.?$", _compact(text)))
                    and re.search(re.escape(match[1]) + r"\d" + re.escape(number) + ",$", source[-1])
                    and _separated_operator(lines[-1], number)
                )
            )
        ):
            span["content"] = text.removesuffix(".")
            spans.append({"type": "text", "content": ",", "styles": []})
            changes.append("terminal comma")
            break
        if (
            0 < i < len(spans) - 1
            and spans[i - 1]["type"] == spans[i + 1]["type"] == "text"
            and text.endswith(number)
            and text.count("(") == text.count(")")
            and spans[i - 1]["content"].count("(") == spans[i - 1]["content"].count(")") + 1
        ):
            following = _compact(spans[i + 1]["content"])[:4]
            if (
                following.isalpha()
                and len(following) == 4
                and re.search(r"(?<![\d.])" + re.escape(number + ")" + following), "".join(source))
            ):
                if spans[i + 1].get("styles"):
                    spans.insert(i + 1, {"type": "text", "content": ")", "styles": []})
                else:
                    spans[i + 1]["content"] = ")" + spans[i + 1]["content"]
                changes.append("closing parenthesis")
    return changes


def _grid_forms(forms: list[Box], images: list[Box]) -> list[Box]:
    groups: list[Box] = []
    for f in sorted(forms, key=lambda v: v[1]):
        x, y, right, bottom = f
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1 and right - x > 0.55 and bottom - y > 0.14):
            continue
        panels = [b for b in images if _inside(b, f)]
        if len(panels) < 4:
            continue
        if any(
            min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
            for i, a in enumerate(panels)
            for b in panels[:i]
        ):
            continue
        area = sum((r - left) * (bt - t) for left, t, r, bt in panels)
        if area < 0.92 * (right - x) * (bottom - y) or any(
            (b[2] - b[0]) > 0.6 * (right - x) or (b[3] - b[1]) > 0.6 * (bottom - y) for b in panels
        ):
            continue
        if groups and groups[-1][3] > y:
            return []
        groups.append(f)
    return groups


def _gallery(blocks: list[Block], forms: list[Box], images: list[Box]) -> list[tuple[Box, Block]]:
    grids = _grid_forms(forms, images)
    if not grids or not blocks:
        return []
    captions: list[Block] = []
    counts = [0] * len(grids)
    for b in blocks:
        if not b.get("bbox") or b.get("continues_prev") or b.get("continues_from") or b.get("anchor"):
            return []
        if b["bbox"][3] < grids[0][1] and b["type"] in ("doc_title", "header", "page_number"):
            continue
        if b["bbox"][1] >= grids[-1][3] and b["type"] in ("footer", "page_number"):
            continue
        if b["type"] == "text":
            captions.append(b)
            continue
        owners = [i for i, g in enumerate(grids) if _inside(tuple(b["bbox"]), g)]
        if len(owners) != 1:
            return []
        if b["type"] == "paragraph_title" and _plain(b).isdigit() and b["bbox"][3] - b["bbox"][1] < 0.01:
            continue
        if b["type"] != "image" or [s["type"] for s in b["content"]] not in (["image_body"], ["image_body", "image_caption"]):
            return []
        counts[owners[0]] += 1
        captions.extend(b["content"][1:])
    if min(counts) < 2 or len(captions) != len(grids):
        return []
    result: list[tuple[Box, Block]] = []
    for g, c in zip(grids, sorted(captions, key=lambda v: v["bbox"][1]), strict=True):
        if not (
            -0.001 <= c["bbox"][1] - g[3] < 0.025
            and c["bbox"][0] <= g[0]
            and c["bbox"][2] >= g[2]
            and c["content"]
            and re.match(r"Fig(?:ure|\.)\s+\d+", str(c["content"][0].get("content", "")), re.I)
        ):
            return []
        if result and result[-1][1]["bbox"][3] > g[1]:
            return []
        result.append((g, c))
    return result


def repair_hybrid_geometry(
    pages: list[Block],
    extensions: dict[str, Any],
    pdf_document: Any | None = None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
    *,
    is_full_document: bool = True,
) -> list[dict[str, Any]]:
    """Apply deterministic author-year joins, figure-grid grouping, column split, and mark repairs."""
    events: list[dict[str, Any]] = []
    for pi, page in enumerate(pages):
        phys_idx = int(page["page_idx"])
        blocks = page["blocks"]
        for i in _join_authors(blocks):
            events.append({"page": phys_idx + 1, "kind": "author and year", "index": i})

        resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
        if resolved is None:
            continue
        local_idx, source = resolved
        if source.rotation:
            continue
        w, h = source.size

        def absolute(b: list[float] | tuple[float, ...]) -> Box:
            return (float(b[0]) * w, float(b[1]) * h, float(b[2]) * w, float(b[3]) * h)

        def normalized(boxes: list[Any]) -> list[Box]:
            return [(float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h) for b in boxes]

        chars: list[dict[str, Any]] | None = None
        if (
            is_full_document
            and sum(b["type"] == "image" for b in blocks) >= 2
            and local_idx + 1 == pdf_document.page_count
            and not any("continues_from" in b for p in pages for b in p["blocks"])
            and not any(b.get("type") == "image" and len(b.get("content", [])) == 2 and any(
                c.get("type") == "image_body" and c.get("bbox") == b.get("bbox") for c in b["content"]
            ) and sum(bb["type"] == "image" for bb in blocks) == 2 and not any(
                bb.get("type") == "image" and len(bb.get("content", [])) == 1 for bb in blocks
            ) for b in blocks)
        ):
            groups = _gallery(
                blocks,
                normalized(pdf_document.get_page_form_bboxes(local_idx)),
                normalized(pdf_document.get_page_image_bboxes(local_idx)),
            )
            if groups:
                chars = source.get_chars()
                if any(_visible_in(chars, absolute(box)) for box, _ in groups):
                    groups = []
            if groups:
                manifest_assets = (
                    extensions.setdefault("docvortex_asset_manifest", {"version": 1, "assets": {}})
                    .setdefault("assets", {})
                )
                prefix = [b for b in blocks if b["bbox"][3] < groups[0][0][1]]
                removed_paths = [
                    b["content"][0].get("image_path")
                    for b in blocks
                    if b["type"] == "image" and b.get("content") and b["content"][0].get("image_path")
                ]
                for rp in removed_paths:
                    manifest_assets.pop(rp, None)
                new_blocks = list(prefix)
                start = max((b["index"] for b in prefix), default=-1) + 1
                for box, caption in groups:
                    payload = pdf_document.render_image(local_idx, bbox=box, scale=320 / 72, image_format="jpeg").data
                    data_uri = "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
                    i = start + 2 * (len(new_blocks) - len(prefix))
                    asset_key = f"images/page_{phys_idx}_image_{i}.jpg"
                    manifest_assets[asset_key] = {
                        "kind": "pdf_crop",
                        "dpi": 320,
                        "max_upscale_dpi": 320,
                        "auto_upscale": False,
                        "bbox": list(box),
                        "angle": 0,
                        "page_idx": phys_idx,
                        "block_type": "image",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                    body = {
                        "bbox": list(box),
                        "content": "",
                        "image_base64": data_uri,
                        "index": i,
                        "type": "image_body",
                    }
                    new_blocks.append(
                        {
                            "bbox": list(box),
                            "index": i,
                            "type": "image",
                            "content": [body, {**caption, "type": "image_caption", "index": i + 1}],
                        }
                    )
                trailing = [
                    b
                    for b in blocks
                    if b.get("type") in {"footer", "page_number"}
                    and isinstance(b.get("bbox"), (list, tuple))
                    and len(b["bbox"]) == 4
                    and b["bbox"][1] >= groups[-1][0][3]
                ]
                new_blocks.extend(trailing)
                page["blocks"] = new_blocks
                events.append({"page": phys_idx + 1, "kind": "figure groups", "groups": len(groups)})
                continue

        next_block = None
        if pi + 1 < len(pages) and int(pages[pi + 1]["page_idx"]) == phys_idx + 1:
            next_block = next((v for v in pages[pi + 1]["blocks"] if v["type"] not in _FURNITURE), None)
        last = next((b for b in reversed(blocks) if b["type"] not in (*_FURNITURE, "aside_text")), None)
        for b in blocks:
            if not b.get("bbox"):
                continue
            if b["type"] == "table":
                for child in b["content"]:
                    if child.get("type") != "table_body" or "<tbody>" not in str(child.get("content", "")):
                        continue
                    if chars is None:
                        chars = source.get_chars()
                    old = child["content"]
                    child["content"] = _restore_column(old, chars, absolute(b["bbox"]))
                    if child["content"] != old:
                        events.append({"page": phys_idx + 1, "kind": "column", "index": b["index"]})
            if b["type"] == "text" and any(isinstance(s, dict) and s.get("type") == "equation_inline" for s in b["content"]):
                if chars is None:
                    chars = source.get_chars()
                for event in _repair_marks(b, _lines_in(chars, absolute(b["bbox"])), next_block if b is last else None):
                    events.append({"page": phys_idx + 1, "kind": event, "index": b["index"]})
    return events


# 3. Table decimal repair
def _has_exact_native_pair(native_stream: str, val: str, sd: str) -> bool:
    pattern = re.compile(r"(?<![0-9.])" + re.escape(val) + r"\s*\(\s*±\s*" + re.escape(sd) + r"\s*\)")
    return pattern.search(native_stream) is not None


def _unique_decimal_candidate(native_ns: str, val: str, sd_bad: str) -> tuple[str | None, str | None]:
    if _has_exact_native_pair(native_ns, val, sd_bad):
        return None, None
    if sd_bad.count(".") == 2 and sd_bad.startswith("."):
        cand, kind = sd_bad[1:], "double_dot"
    elif sd_bad.count(".") == 1 and sd_bad.startswith(".") and len(sd_bad) >= 3:
        cand, kind = f"{sd_bad[1]}.{sd_bad[2:]}", "shift_10x"
    else:
        return None, None
    if not _has_exact_native_pair(native_ns, val, cand):
        return None, None
    digits = sd_bad.replace(".", "")
    placements: set[str] = {digits, f".{digits}", f"0.{digits}"}
    for split_idx in range(1, len(digits)):
        placements.add(f"{digits[:split_idx]}.{digits[split_idx:]}")
    for alt in placements:
        if alt != cand and _has_exact_native_pair(native_ns, val, alt):
            return None, None
    return cand, kind


def repair_table_decimals(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Repair VLM ±.XX 10x decimal-shift and double-dot cells when uniquely supported by native PDF text."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page_dict in pages:
        phys_idx = int(page_dict["page_idx"])
        resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
        if resolved is None:
            continue
        _, page = resolved
        if page.rotation:
            continue
        for block in page_dict.get("blocks", []):
            if block.get("type") != "table" or not isinstance(block.get("bbox"), (list, tuple)) or len(block["bbox"]) != 4:
                continue
            native_ns: str | None = None
            for child in block.get("content", []):
                if not isinstance(child, dict) or child.get("type") != "table_body":
                    continue
                raw_html = child.get("content")
                if not isinstance(raw_html, str) or not _PM_DOT_RE.search(raw_html):
                    continue
                if native_ns is None:
                    native_ns = _native_table_stream(page, block["bbox"])
                if not native_ns:
                    break
                out_parts: list[str] = []
                edits: list[dict[str, Any]] = []
                cursor = 0
                for match in _PM_DOT_RE.finditer(raw_html):
                    cand, kind = _unique_decimal_candidate(native_ns, match.group("val"), match.group("sd"))
                    if cand is None or kind is None:
                        continue
                    sd_start, sd_end = match.span("sd")
                    out_parts.extend((raw_html[cursor:sd_start], cand))
                    cursor = sd_end
                    before = match.group(0)
                    rel_s, rel_e = sd_start - match.start(0), sd_end - match.start(0)
                    edits.append(
                        {
                            "page": phys_idx + 1,
                            "index": block.get("index"),
                            "kind": kind,
                            "before": before,
                            "after": before[:rel_s] + cand + before[rel_e:],
                        }
                    )
                if edits:
                    out_parts.append(raw_html[cursor:])
                    child["content"] = "".join(out_parts)
                    events.extend(edits)
    return events


# 4. Table apostrophe synchronization
def sync_table_apostrophes(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Synchronize alphabetic-bounded apostrophes in table_body HTML against native PDF text."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page_dict in pages:
        phys_idx = int(page_dict["page_idx"])
        resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
        if resolved is None:
            continue
        _, page = resolved
        if page.rotation:
            continue
        for block in page_dict.get("blocks", []):
            if block.get("type") != "table" or not isinstance(block.get("bbox"), (list, tuple)) or len(block["bbox"]) != 4:
                continue
            native_stream: str | None = None
            for child in block.get("content", []):
                if not isinstance(child, dict) or child.get("type") != "table_body":
                    continue
                raw_html = child.get("content")
                if not isinstance(raw_html, str) or not _APOS_RE.search(raw_html):
                    continue
                if native_stream is None:
                    native_stream = _native_table_stream(page, block["bbox"])
                if not native_stream:
                    break
                segments = re.split(r"(<eq>.*?</eq>|<[^>]+>)", raw_html, flags=re.IGNORECASE | re.DOTALL)
                out_parts: list[str] = []
                edits: list[dict[str, Any]] = []
                for seg_idx, segment in enumerate(segments):
                    if seg_idx % 2 == 1 or not _APOS_RE.search(segment):
                        out_parts.append(segment)
                        continue
                    cursor = 0
                    for match in _APOS_RE.finditer(segment):
                        left, apos, right = match.group("left"), match.group("apos"), match.group("right")
                        has_curly = (
                            re.search(
                                rf"(?<![A-Za-z]){re.escape(left)}{_CURLY_APOS}{re.escape(right)}(?![A-Za-z])",
                                native_stream,
                            )
                            is not None
                        )
                        has_ascii = (
                            re.search(rf"(?<![A-Za-z]){re.escape(left)}'{re.escape(right)}(?![A-Za-z])", native_stream)
                            is not None
                        )
                        if has_curly == has_ascii:
                            continue
                        if has_curly and apos != _CURLY_APOS:
                            replacement = _CURLY_APOS
                        elif has_ascii and apos == _CURLY_APOS:
                            replacement = _ASCII_APOS_HTML
                        else:
                            continue
                        a_start, a_end = match.span("apos")
                        out_parts.extend((segment[cursor:a_start], replacement))
                        cursor = a_end
                        before = match.group(0)
                        rel_s, rel_e = a_start - match.start(0), a_end - match.start(0)
                        edits.append(
                            {
                                "page": phys_idx + 1,
                                "index": block.get("index"),
                                "before": before,
                                "after": before[:rel_s] + replacement + before[rel_e:],
                            }
                        )
                    out_parts.append(segment[cursor:])
                if edits:
                    child["content"] = "".join(out_parts)
                    events.extend(edits)
    return events


# 5. Prose tab cleanup
def _walk_tab_content(
    content: Any,
    events: list[dict[str, Any]],
    page_1based: int,
    block_index: Any,
    *,
    allow_text: bool,
) -> None:
    if not isinstance(content, list):
        return
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "")
        if item_type in _TAB_SKIP_TYPES:
            continue
        nested = item.get("content")
        if isinstance(nested, list):
            next_allow = allow_text or (item_type in _TAB_BLOCK_TYPES)
            _walk_tab_content(nested, events, page_1based, item.get("index", block_index), allow_text=next_allow)
            continue
        if allow_text and item_type == "text" and isinstance(nested, str) and "\t" in nested:
            tabs_count = nested.count("\t")
            cleaned = _TAB_RUN_RE.sub(" ", nested)
            if cleaned != nested:
                item["content"] = cleaned
                events.append({"page": page_1based, "index": block_index, "tabs_replaced": tabs_count})


def clean_prose_tabs(pages: list[Block]) -> list[dict[str, Any]]:
    """Collapse literal tab characters in prose, heading, caption, footnote, ref, and list text spans."""
    events: list[dict[str, Any]] = []
    for page in pages:
        page_1based = int(page.get("page_idx", 0)) + 1
        for block in page.get("blocks", []):
            btype = str(block.get("type") or "")
            if btype in _TAB_SKIP_TYPES:
                continue
            allow_top = btype in _TAB_BLOCK_TYPES
            if allow_top or btype in {"image", "table"}:
                _walk_tab_content(block.get("content"), events, page_1based, block.get("index"), allow_text=allow_top)
    return events


# 6. Header/footer newline cleanup
def clean_header_footer_newlines(pages: list[Block]) -> list[dict[str, Any]]:
    """Collapse newline runs inside page header and footer text spans to a single space."""
    events: list[dict[str, Any]] = []
    for page in pages:
        page_1based = int(page.get("page_idx", 0)) + 1
        for block in page.get("blocks", []):
            if str(block.get("type") or "") not in _HEADER_FOOTER_TYPES:
                continue
            content = block.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "text":
                    continue
                text = item.get("content")
                if not isinstance(text, str) or ("\n" not in text and "\r" not in text):
                    continue
                nl_count = text.count("\n") + text.count("\r")
                cleaned = _NEWLINE_RUN_RE.sub(" ", text)
                if cleaned != text:
                    item["content"] = cleaned
                    events.append({"page": page_1based, "index": block.get("index"), "newlines_replaced": nl_count})
    return events


# 7. False-bold regular font cleanup
def _classify_font(font: dict[str, Any]) -> tuple[str, str]:
    clean_name = _SUBSET_PREFIX_RE.sub("", str(font.get("name") or ""))
    raw_weight = font.get("weight")
    try:
        weight = float(raw_weight) if raw_weight is not None else None
    except (TypeError, ValueError):
        weight = None
    try:
        flags = int(font.get("flags") or 0)
    except (TypeError, ValueError):
        flags = 0

    is_force_bold = bool(flags & _FORCE_BOLD_FLAG)
    is_bold_name = bool(_BOLD_OR_MEDIUM_FONT_RE.search(clean_name))
    is_explicit_regular = bool(_EXPLICIT_REGULAR_FONT_RE.search(clean_name))
    if weight is not None and weight >= 600 and not is_force_bold and not is_bold_name and is_explicit_regular:
        return clean_name, "false_bold_regular"
    if is_force_bold or is_bold_name or (weight is not None and weight >= 600):
        return clean_name, "genuine_bold"
    return clean_name, "other"


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text).lower()


def _bbox_contains_center(bbox_norm: Any, char_bbox: Box, page_w: float, page_h: float) -> bool:
    if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
        return False
    cx = (char_bbox[0] + char_bbox[2]) / 2.0
    cy = (char_bbox[1] + char_bbox[3]) / 2.0
    x0, y0, x1, y1 = (
        float(bbox_norm[0]) * page_w,
        float(bbox_norm[1]) * page_h,
        float(bbox_norm[2]) * page_w,
        float(bbox_norm[3]) * page_h,
    )
    return x0 - 1.0 <= cx <= x1 + 1.0 and y0 - 1.0 <= cy <= y1 + 1.0


def _collect_bold_spans(content: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return found
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and isinstance(item.get("content"), str):
            styles = item.get("styles")
            if isinstance(styles, list) and "bold" in styles:
                found.append(item)
        elif isinstance(item.get("content"), list):
            found.extend(_collect_bold_spans(item["content"]))
    return found


def strip_false_bold_regular_fonts(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Strip bold styles caused by regular-named fonts carrying inflated PDF font weights (>=600)."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page in pages:
        phys_idx = int(page.get("page_idx", 0))
        resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
        if resolved is None:
            continue
        _, page_obj = resolved
        if int(getattr(page_obj, "rotation", 0) or 0) % 360 != 0:
            continue
        chars = page_obj.get_chars()
        if not chars:
            continue

        classified: list[tuple[Box, str, str, str]] = []
        has_false_bold = False
        for ch_info in chars:
            ch = str(ch_info.get("char") or "")
            if not ch.strip():
                continue
            font = ch_info.get("font")
            if not isinstance(font, dict):
                continue
            clean_name, kind = _classify_font(font)
            if kind == "false_bold_regular":
                has_false_bold = True
            bbox = ch_info.get("bbox")
            if bbox is not None:
                try:
                    bx0, by0, bx1, by1 = (float(v) for v in bbox)
                except (TypeError, ValueError):
                    continue
                classified.append(((bx0, by0, bx1, by1), ch, clean_name, kind))

        if not has_false_bold:
            continue
        page_w, page_h = page_obj.size
        if page_w <= 0 or page_h <= 0:
            continue
        page_1based = phys_idx + 1
        for block in page.get("blocks", []):
            if str(block.get("type") or "") not in _BOLD_BLOCK_TYPES:
                continue
            bold_spans = _collect_bold_spans(block.get("content"))
            if not bold_spans:
                continue
            fb_chars: list[str] = []
            gb_chars: list[str] = []
            fb_fonts: set[str] = set()
            for cbbox, ch, clean_name, kind in classified:
                if not _bbox_contains_center(block.get("bbox"), cbbox, page_w, page_h):
                    continue
                if kind == "false_bold_regular":
                    fb_chars.append(ch)
                    fb_fonts.add(clean_name)
                elif kind == "genuine_bold":
                    gb_chars.append(ch)
            if not fb_chars:
                continue
            if not gb_chars:
                for span in bold_spans:
                    span["styles"] = [s for s in span["styles"] if s != "bold"]
                    events.append(
                        {
                            "page": page_1based,
                            "index": block.get("index"),
                            "chars": len(span["content"]),
                            "fonts": sorted(fb_fonts),
                        }
                    )
            else:
                fb_norm = _norm_alnum("".join(fb_chars))
                gb_norm = _norm_alnum("".join(gb_chars))
                for span in bold_spans:
                    sp_norm = _norm_alnum(span["content"])
                    if sp_norm and sp_norm in fb_norm and sp_norm not in gb_norm:
                        span["styles"] = [s for s in span["styles"] if s != "bold"]
                        events.append(
                            {
                                "page": page_1based,
                                "index": block.get("index"),
                                "chars": len(span["content"]),
                                "fonts": sorted(fb_fonts),
                            }
                        )
    return events


# 8. Operator macro formatting
def _format_operator_call(text: str, source: str) -> str:
    hits = list(_OP_CALL_RE.finditer(text))
    if len(hits) != 1:
        return text
    hit = hits[0]
    name = hit["name"]
    if len(re.findall(r"(?<![A-Za-z0-9])" + re.escape(name) + r"\(", source)) != 1:
        return text
    left = text.index("\\", hit.end("prefix"))
    return text[:left] + r"\operatorname{" + name + "}" + text[hit.end() :]


def project_operator_macros(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Promote source-verified function names in display equations to \\operatorname{...}."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page in pages:
        phys_idx = int(page["page_idx"])
        chars: list[dict[str, Any]] | None = None
        for block in page["blocks"]:
            if block["type"] != "equation" or not _OP_CALL_RE.search(str(block.get("content", ""))) or not block.get("bbox"):
                continue
            resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
            if resolved is None:
                continue
            _, physical = resolved
            if physical.rotation:
                continue
            if chars is None:
                chars = physical.get_chars()
            w, h = physical.size
            x, y, r, b = block["bbox"]
            source = "".join(
                str(c["char"])
                for c in chars
                if x * w <= (float(c["bbox"][0]) + float(c["bbox"][2])) / 2.0 <= r * w
                and y * h <= (float(c["bbox"][1]) + float(c["bbox"][3])) / 2.0 <= b * h
                and c.get("text_render_mode") not in (3, 7)
                and c.get("text_is_visible") is not False
                and not c.get("rotation")
                and not c.get("writing_angle")
            )
            old = block["content"]
            new = _format_operator_call(old, source)
            if old != new:
                events.append({"page": phys_idx + 1, "index": block["index"], "before": old, "after": new})
                block["content"] = new
    return events


# 9. Dual-index assignment recovery
def _native_assignment_row(chars: list[dict[str, Any]], expected: list[tuple[str, str, str, str]]) -> bool:
    visible = [
        c
        for c in chars
        if str(c["char"]).strip() and c.get("text_render_mode") not in (3, 7) and c.get("text_is_visible") is not False
    ]
    if any(len(str(c["char"])) != 1 for c in visible):
        return False
    stream = "".join(str(c["char"]) for c in visible)
    last = -1
    baseline: float | None = None
    for base, up, down, number in expected:
        atom = base + up + down + "=" + number
        if stream.count(atom) != 1:
            return False
        pos = stream.index(atom)
        if pos <= last or stream[pos + len(atom) : pos + len(atom) + 1] not in ("", ",", "."):
            return False
        if last >= 0 and stream[last:pos] not in (",", ",and"):
            return False
        last = pos + len(atom)
        part = visible[pos:last]
        if any(c.get("rotation") or c.get("writing_angle") or not c.get("origin") or c.get("is_generated") for c in part):
            return False
        a, u, d, eq, *digits = part
        em = float((a.get("font") or {}).get("size", 0))
        x, y = float(a["origin"][0]), float(a["origin"][1])
        if em <= 0 or (baseline is not None and abs(baseline - y) > 0.1 * em):
            return False
        baseline = y
        if any(abs(float(c["origin"][1]) - y) > 0.1 * em for c in (eq, *digits)):
            return False
        if not (0.2 * em < y - float(u["origin"][1]) < 0.8 * em and 0.2 * em < float(d["origin"][1]) - y < 0.8 * em):
            return False
        if abs(float(u["origin"][0]) - float(d["origin"][0])) > 0.3 * em:
            return False
        if not all(
            x < float(c["origin"][0]) < float(eq["origin"][0]) < x + 2.5 * em
            and 0.45 * em < float((c.get("font") or {}).get("size", 0)) < 0.95 * em
            for c in (u, d)
        ):
            return False
        if not all(float(a_c["origin"][0]) < float(b_c["origin"][0]) for a_c, b_c in zip([eq, *digits], digits, strict=False)):
            return False
    return stream[last:] in ("", ".")


def _assignment_row_spans(spans: list[dict[str, Any]], chars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not spans or spans[-1].get("type") != "equation_inline":
        return spans
    final = _ASSIGN_FINAL_RE.fullmatch(str(spans[-1].get("content", "")))
    if not final:
        return spans
    start = len(spans) - 1
    while (
        start
        and spans[start - 1].get("type") == "text"
        and spans[start - 1].get("styles", []) in ([], ["superscript"], ["subscript"])
    ):
        start -= 1
    pieces = spans[start:-1]
    raw = "".join(str(s["content"]) for s in pieces)
    hits = list(_ASSIGN_PLAIN_RE.finditer(raw))
    if len(hits) < 2 or not raw.endswith((", ", ", and ")):
        return spans
    first = hits[0].start()
    if first and not raw[first - 1].isspace():
        return spans
    base, down = hits[0][1], hits[0][3]
    if (unicodedata.normalize("NFKC", base), unicodedata.normalize("NFKC", down)) != final.group(1, 2):
        return spans
    values = [h.groups() for h in hits] + [(base, final[3], down, final[4])]
    if len({v[1] for v in values}) != len(values) or any(v[0] != base or v[2] != down for v in values):
        return spans
    if not _native_assignment_row(chars, values):
        return spans
    prefix = list(spans[:start])
    cursor = 0
    for piece in pieces:
        stop = cursor + len(piece["content"])
        if cursor < first:
            prefix.append({**piece, "content": piece["content"][: first - cursor]})
        if stop > first:
            if set(piece) - {"content", "styles", "type"}:
                return spans
            if piece.get("styles"):
                expected_grp = 2 if piece["styles"] == ["superscript"] else 3
                if not any(h.span(expected_grp) == (cursor, stop) for h in hits):
                    return spans
        cursor = stop
    for i, (_, up, _, value) in enumerate(values):
        tex = f"{final[1]}_{{{final[2]}}}^{{{up}}} = {value}"
        if i == len(hits):
            prefix.append({**spans[-1], "content": tex + final[5]})
            break
        separator = raw[hits[i].end() : hits[i + 1].start() if i + 1 < len(hits) else len(raw)]
        if separator not in (", ", ", and "):
            return spans
        prefix.extend([{"type": "equation_inline", "content": tex}, {"type": "text", "styles": [], "content": separator}])
    return prefix


def recover_dual_index_assignments(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Recover repeated dual-index inline assignments verified by native glyph coordinates."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page in pages:
        phys_idx = int(page["page_idx"])
        chars: list[dict[str, Any]] | None = None
        for b in page["blocks"]:
            if b["type"] != "text" or not b.get("bbox") or not b.get("content"):
                continue
            tail = b["content"][-1]
            if tail.get("type") != "equation_inline" or not _ASSIGN_FINAL_RE.fullmatch(str(tail.get("content", ""))):
                continue
            resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
            if resolved is None:
                continue
            _, physical = resolved
            if physical.rotation:
                continue
            if chars is None:
                chars = physical.get_chars()
            w, h = physical.size
            x, y, r, t = b["bbox"]
            local = [
                c
                for c in chars
                if x * w <= (float(c["bbox"][0]) + float(c["bbox"][2])) / 2.0 <= r * w
                and y * h <= (float(c["bbox"][1]) + float(c["bbox"][3])) / 2.0 <= t * h
            ]
            spans = _assignment_row_spans(b["content"], local)
            if spans != b["content"]:
                events.append({"page": phys_idx + 1, "index": b["index"], "before": b["content"], "after": spans})
                b["content"] = spans
    return events


# 10. Split decimal + unit recovery
def _contiguous_decimal_unit(chars: list[dict[str, Any]], label: str, value: str) -> bool:
    glyphs = [
        c
        for c in chars
        if str(c["char"]).strip() and c.get("text_render_mode") not in (3, 7) and c.get("text_is_visible") is not False
    ]
    if any(len(str(c["char"])) != 1 for c in glyphs):
        return False
    stream = "".join(str(c["char"]) for c in glyphs)
    anchor = label + "=" + value
    if stream.count(label + "=") != 1 or stream.count(anchor) != 1:
        return False
    pos = stream.index(anchor)
    if any(
        c.get("rotation") or c.get("writing_angle") or c.get("is_generated") or not c.get("origin")
        for c in glyphs[pos : pos + len(anchor)]
    ):
        return False
    part = glyphs[pos + len(label) + 1 : pos + len(anchor)]
    em = float((part[0].get("font") or {}).get("size", 0))
    if not em or abs(float(glyphs[pos]["origin"][1]) - float(part[0]["origin"][1])) > 0.1 * em:
        return False
    if any(abs(float(c["origin"][1]) - float(part[0]["origin"][1])) > 0.1 * em for c in part):
        return False
    if any(
        abs(float(b_c["bbox"][0]) - float(a_c["bbox"][2])) > 0.08 * em or float(a_c["origin"][0]) >= float(b_c["origin"][0])
        for a_c, b_c in zip(part, part[1:], strict=False)
    ):
        return False
    end = pos + len(anchor)
    return end == len(glyphs) or float(glyphs[end]["bbox"][0]) - float(part[-1]["bbox"][2]) > 0.1 * em


def recover_split_decimal_units(
    pages: list[Block],
    pdf_document: Any | None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Reunite split decimal-unit pairs only when uniquely contiguous in native PDF glyphs."""
    events: list[dict[str, Any]] = []
    if pdf_document is None:
        return events
    for page in pages:
        phys_idx = int(page["page_idx"])
        chars: list[dict[str, Any]] | None = None
        for block in page["blocks"]:
            if block["type"] != "text" or not block.get("bbox"):
                continue
            spans = block["content"]
            if not any(s.get("type") == "text" and _DEC_RIGHT_RE.match(str(s.get("content", ""))) for s in spans):
                continue
            resolved = _resolve_local_page(pdf_document, phys_idx, local_idx_by_page_idx)
            if resolved is None:
                continue
            _, physical = resolved
            if physical.rotation:
                continue
            if chars is None:
                chars = physical.get_chars()
            w, h = physical.size
            x, y, r, t = block["bbox"]
            local = [
                c
                for c in chars
                if x * w <= (float(c["bbox"][0]) + float(c["bbox"][2])) / 2.0 <= r * w
                and y * h <= (float(c["bbox"][1]) + float(c["bbox"][3])) / 2.0 <= t * h
            ]
            for i, (a, b) in enumerate(zip(spans, spans[1:], strict=False)):
                if a.get("type") != "equation_inline" or b.get("type") != "text" or b.get("styles") or b.get("link"):
                    continue
                left = _DEC_LEFT_RE.fullmatch(str(a.get("content", "")))
                right = _DEC_RIGHT_RE.match(str(b.get("content", "")))
                if not left or not right:
                    continue
                if not _contiguous_decimal_unit(local, left[1] + (left[2] or ""), left[3] + right[1] + right[2]):
                    continue
                a["content"] += right[1] + r"\mathrm{" + right[2] + "}"
                b["content"] = b["content"][right.end() :]
                events.append({"page": phys_idx + 1, "block": block["index"], "span": i, "value": a["content"]})
    return events


# 11. Statistical clause formatting
def _stat_clauses(value: str) -> list[str] | None:
    triple = _STAT_GROUP_RE.fullmatch(value)
    if triple:
        parts = [v for v in triple.group(1, 2, 3) if v]
        parts[-1] += triple[4]
    elif any(re.fullmatch(pattern, value) for pattern in (_STAT_TEST, _STAT_PROB, _STAT_EFFECT)):
        parts = [value]
    else:
        return None
    return [re.sub(r" *([=<>]) *", r" \1 ", s) for s in parts]


def apply_statistical_clause_formatting(pages: list[Block]) -> list[dict[str, Any]]:
    """Split and space recognized inline statistical clauses without modifying numbers or operators."""
    events: list[dict[str, Any]] = []
    for p in pages:
        for block in p["blocks"]:
            if block["type"] != "text":
                continue
            before = block["content"]
            after: list[dict[str, Any]] = []
            for i, span in enumerate(before):
                if span.get("type") != "equation_inline" or set(span) != {"content", "type"}:
                    after.append(span)
                    continue
                value = str(span["content"])
                parts = _stat_clauses(value)
                if not parts:
                    match = _STAT_DESC_RE.fullmatch(value)
                    if (
                        match
                        and i
                        and before[i - 1].get("type") == "text"
                        and str(before[i - 1].get("content", "")).rstrip().endswith(";")
                    ):
                        value = match[1] + r"\mathrm{SD}" + match[2]
                    after.append({**span, "content": value})
                    continue
                for j, part in enumerate(parts):
                    if j:
                        after.append({"type": "text", "content": ", ", "styles": []})
                    after.append({"type": "equation_inline", "content": part})
            for idx in range(1, len(after) - 1):
                prev_s, cur_s, next_s = after[idx - 1], after[idx], after[idx + 1]
                if (
                    prev_s.get("type") == "equation_inline"
                    and next_s.get("type") == "equation_inline"
                    and cur_s.get("type") == "text"
                    and set(cur_s) <= {"content", "styles", "type"}
                    and not cur_s.get("styles")
                    and str(cur_s.get("content", "")).strip() in {"", "."}
                    and re.fullmatch(_STAT_PROB, str(prev_s.get("content", "")))
                    and re.fullmatch(_STAT_EFFECT, str(next_s.get("content", "")))
                ):
                    after[idx] = {"type": "text", "content": ", ", "styles": []}
            if before != after:
                events.append({"page": p["page_idx"] + 1, "index": block["index"], "before": before, "after": after})
                block["content"] = after
    return events


def apply_hybrid_refinements(
    doc: dict[str, Any],
    *,
    pdf_document: Any | None = None,
    local_idx_by_page_idx: Mapping[int, int] | None = None,
    is_full_document: bool = True,
    parse_mode: str | None = None,
    ocr_page_indices: Collection[int] | None = None,
) -> dict[str, Any]:
    """Run all deterministic Hybrid PDF refinement passes in validated RC2.3 order."""
    pages = doc.get("pages", [])
    extensions = doc.setdefault("extensions", {})
    resolved_mode = parse_mode
    if resolved_mode is None:
        ext_mineru = extensions.get("mineru") if isinstance(extensions, Mapping) else None
        if isinstance(ext_mineru, Mapping):
            resolved_mode = ext_mineru.get("parse_mode")
    if resolved_mode is None:
        meta = doc.get("metadata")
        meta_mineru = meta.get("mineru") if isinstance(meta, Mapping) else None
        if isinstance(meta_mineru, Mapping):
            resolved_mode = meta_mineru.get("parse_mode")
    effective_pdf = None if str(resolved_mode or "").strip().lower() == "ocr" else pdf_document
    ocr_pages = {int(i) for i in ocr_page_indices} if ocr_page_indices else set()
    pdf_pages = (
        [p for p in pages if int(p["page_idx"]) not in ocr_pages]
        if (effective_pdf is not None and ocr_pages)
        else pages
    )
    skip = {s.strip() for s in os.environ.get("DOCVORTEX_HYBRID_REFINE_SKIP", "").split(",") if s.strip()}

    def _run(name: str, fn: Any) -> list[dict[str, Any]]:
        if name in skip:
            return []
        return fn()

    events: dict[str, list[dict[str, Any]]] = {
        "reference_recovery": _run(
            "reference_recovery",
            lambda: recover_trailing_references(pages) if is_full_document else [],
        ),
        "geometry_repairs": _run(
            "geometry_repairs",
            lambda: repair_hybrid_geometry(
                pdf_pages,
                extensions,
                effective_pdf,
                local_idx_by_page_idx,
                is_full_document=is_full_document,
            ),
        ),
        "table_decimal_repair": _run(
            "table_decimal_repair",
            lambda: repair_table_decimals(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "table_quote_sync": _run(
            "table_quote_sync",
            lambda: sync_table_apostrophes(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "tab_whitespace_cleanup": _run("tab_whitespace_cleanup", lambda: clean_prose_tabs(pages)),
        "header_newline_cleanup": _run("header_newline_cleanup", lambda: clean_header_footer_newlines(pages)),
        "false_bold_cleanup": _run(
            "false_bold_cleanup",
            lambda: strip_false_bold_regular_fonts(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "operator_formatting": _run(
            "operator_formatting",
            lambda: project_operator_macros(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "assignment_recovery": _run(
            "assignment_recovery",
            lambda: recover_dual_index_assignments(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "decimal_repair": _run(
            "decimal_repair",
            lambda: recover_split_decimal_units(pdf_pages, effective_pdf, local_idx_by_page_idx),
        ),
        "statistical_formatting": _run("statistical_formatting", lambda: apply_statistical_clause_formatting(pages)),
    }
    return {
        "counts": {name: len(items) for name, items in events.items()},
        "events": events,
    }


__all__ = [
    "apply_hybrid_refinements",
    "apply_statistical_clause_formatting",
    "clean_header_footer_newlines",
    "clean_prose_tabs",
    "project_operator_macros",
    "recover_dual_index_assignments",
    "recover_split_decimal_units",
    "recover_trailing_references",
    "repair_hybrid_geometry",
    "repair_table_decimals",
    "strip_false_bold_regular_fonts",
    "sync_table_apostrophes",
]
