"""Compatibility shim re-exporting docvortex.postprocess.hybrid.roles."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from docvortex.postprocess.hybrid.roles import (
    LABEL,
    NOTE_HEADING,
    _candidate,
    _decide,
    _free,
    _inside,
    _pair,
    _pitch,
    _profile,
    _project,
    _side,
    _text,
    compare,
)
from docvortex.postprocess.hybrid.views import Block, Pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in args.inputs:
        data = path.read_bytes()
        run = compare(json.loads(data))
        runs.append({"input": path.name, "sha256": hashlib.sha256(data).hexdigest(), **run})
        roles = run["roles"]
        print(
            path.name,
            len(roles["chains"]),
            "chains, ownership changes",
            roles["changes"],
            "body changes",
            roles["changed_links"],
        )
    with args.output.open("x", encoding="utf8") as stream:
        json.dump({"revision": 2, "docvortex": version("docvortex"), "runs": runs}, stream, indent=2, allow_nan=False)


__all__ = [
    "LABEL",
    "NOTE_HEADING",
    "Block",
    "Pages",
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
    "main",
]

if __name__ == "__main__":
    main()
