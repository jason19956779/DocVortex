"""Offline DocVortex experiment shim re-exporting docvortex.postprocess.hybrid.views."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from docvortex.postprocess.hybrid.views import (
    SKIP,
    VISUALS,
    Block,
    Pages,
    _changes,
    _id,
    _inventory,
    _ownership,
    _trace,
    _validate,
    replay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for path in args.inputs:
        data = path.read_bytes()
        result = replay(json.loads(data))
        results.append({"input": path.name, "sha256": hashlib.sha256(data).hexdigest(), **result})
        print(
            path.name,
            len(result["current"]),
            "body decisions,",
            len(result["changed_links"]),
            "changed links,",
            len(result["ownership_trials"]),
            "ownership trials",
        )
    report = {"revision": 1, "docvortex": version("docvortex"), "runs": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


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
    "main",
    "replay",
]

if __name__ == "__main__":
    main()
