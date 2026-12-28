"""Link two sibling builds and include the archived fibre counts on their evidence pages."""

import argparse
import csv
import json
import re
from pathlib import Path

from reading_room import install, rows

RESULTS = Path(__file__).with_name("results")
PREFIX = "window.book="


def prepare(root, name, peer, label):
    path = root / "assets" / "book.js"
    raw = path.read_text(encoding="utf8").strip()
    if not raw.startswith(PREFIX) or not raw.endswith(";"):
        raise ValueError(path)
    book = json.loads(raw[len(PREFIX) : -1])
    with (RESULTS / "unroll-fibres.csv").open() as handle:
        fibres = [
            r
            for r in csv.DictReader(handle)
            if r["model"] in ("VOLUTA", "hybrid", "fine")
        ]
    table = "variants" if name == "hybrid" else "points"
    ref = [
        r
        for r in rows(RESULTS / f"unroll-{table}.csv")
        if r.get("variant") == "hybrid" or r.get("pitch") == "2x"
    ]
    if len(ref) != 37 or any(
        any(r[k] != b[k] for k in b) for r, b in zip(ref, book["refs"], strict=True)
    ):
        raise ValueError("This build differs from the published benchmark")
    book.update(edition=label, peer=peer.name, fibres=fibres)
    return path, PREFIX + json.dumps(book, allow_nan=False) + ";\n"


def link(a, b):
    a, b = a.resolve(), b.resolve()
    if (
        a.parent != b.parent
        or a == b
        or not all(re.fullmatch("[a-zA-Z0-9_-]+", p.name) for p in [a, b])
    ):
        raise ValueError("Use two sibling folders with simple names")
    first = prepare(a, "hybrid", b, "Continuity")
    second = prepare(b, "fine", a, "Surface fit")
    for path, value in (first, second):
        install(path.parent.parent)
        path.write_text(value, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hybrid", type=Path)
    p.add_argument("fine", type=Path)
    a = p.parse_args()
    link(a.hybrid, a.fine)
