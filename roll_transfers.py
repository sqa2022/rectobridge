"""Check a winding transfer against a hand trace on both sides of the seam."""

import argparse
import json
from pathlib import Path

import numpy as np

from mates import table
from passage_score import crossings, segments


def displaced(cells):
    """Slide the matches along one edge, preserving both sets of contact cells."""
    cells = cells[np.lexsort((cells[:, 3], cells[:, 2]))]
    wrong = cells.copy()
    wrong[:, 2:] = np.roll(cells[:, 2:], len(cells) // 2, axis=0)
    return wrong


def witnesses(left, right, contacts, starts, ends, offsets):
    """Count one trace at most once per seam, in either direction."""
    fibres = set()
    for a, b, order in [(left, right, [0, 1, 2, 3]), (right, left, [2, 3, 0, 1])]:
        for t, i, j in crossings(a, b, contacts[:, order], offsets):
            if t - starts[i] < 2 or ends[j] - t < 3:
                continue
            if starts[i] + 3 <= starts[j] and ends[j] >= ends[i] + 3:
                fibres.add(int(np.searchsorted(offsets, t, side="right")) - 1)
    return fibres


def evaluate(root, traces, radius):
    record = json.loads((root / "strip.json").read_bytes())
    with np.load(traces / "lengths.npz") as z:
        offsets = np.r_[0, z["counts"].cumsum()]
    starts, ends, tracks = segments(traces, record["maps"], offsets, radius)
    for link in record["links"]:
        row = {
            "left": link["left"],
            "right": link["right"],
            "radius_um": round(radius * 1000),
        }
        a, b = (tracks.get(link[name]) for name in ("left", "right"))
        contacts = np.load(root / link["coords"])
        for name, cells in [("aligned", contacts), ("shifted", displaced(contacts))]:
            row[name] = (
                0
                if a is None or b is None
                else len(witnesses(a, b, cells, starts, ends, offsets))
            )
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    table(a.out, [r for rad in (0.042, 0.084) for r in evaluate(a.root, a.traces, rad)])
