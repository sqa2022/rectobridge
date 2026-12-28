"""Measure alert proximity to published VOLUTA review sites and same-height controls."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from mates import table
from turn_test import reference


def neighbours(mesh, marked, points):
    if not marked.any():
        return np.full(len(points), np.inf)
    return cKDTree(mesh[marked]).query(points)[0]


def inspect(folder, tests):
    """Fixed 24-voxel Euclidean neighbourhood. Off-site nodes have unknown labels."""
    entries = defaultdict(list)
    for row in tests:
        if row["in_this_version"] == "yes":
            entries[row["turn"]].append(row)
    for turn, rows in sorted(entries.items()):
        name = "PHerc0139_" + turn
        mesh = reference(folder, name)
        source = tifffile.imread(folder / name / "source-mark.tif")
        review = tifffile.imread(folder / name / "review.tif")
        good = mesh[..., 2] > 0
        sites = np.array([[int(r[k]) for k in "xyz"] for r in rows])
        for row, pos in zip(rows, sites, strict=True):
            same = good & (np.abs(mesh[..., 2] - pos[2]) <= 8)
            controls = mesh[same]
            controls = controls[cKDTree(sites).query(controls)[0] > 96]
            targets = np.vstack([pos, controls])
            a = neighbours(mesh, good & (source != 1), targets) <= 24
            b = neighbours(mesh, good & (review > 0), targets) <= 24
            yield {
                "turn": turn,
                "window": row["window"],
                "kind": row["kind"],
                "originally_marked": int(row["marked"] == "yes"),
                "source": int(a[0]),
                "review": int(b[0]),
                "either": int(a[0] or b[0]),
                "controls": len(controls),
                "source_controls": int(a[1:].sum()),
                "review_controls": int(b[1:].sum()),
                "either_controls": int((a[1:] | b[1:]).sum()),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["turns", "sites", "output"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with args.sites.open() as f:
        rows = list(inspect(args.turns, csv.DictReader(f)))
    table(args.output, rows)
    for key in ("source", "review", "either"):
        print(
            key,
            sum(r[key] for r in rows),
            len(rows),
            sum(r[key + "_controls"] for r in rows),
            sum(r["controls"] for r in rows),
        )
