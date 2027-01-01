"""Report both sides of every seam in level-zero CT coordinates."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from repair import read_mesh


def address(tile, row, column):
    return (tile["map"], row - tile["row"], column - tile["column"] + tile["start"])


def seams(folder, every=False):
    data = json.loads((folder / "layout.json").read_bytes())
    for entry in data["segments"]:
        root = (folder / entry["folder"]).resolve()
        if root.parent != folder.resolve():
            raise ValueError("Invalid TIFXYZ location")
        grid, meta = read_mesh(root, native=False)
        scale = meta.get("scale_factor", 1)
        plan = entry["tiles"]
        for a, b in itertools.pairwise(plan):
            x = b["column"]
            ok = (grid[:, x - 1 : x + 1, 2] > 0).all(1)
            rows = np.flatnonzero(ok[:-1] & ok[1:])
            for y in rows if every else rows[len(rows) // 2 : len(rows) // 2 + 1]:
                xyz = grid[y, x - 1 : x + 1] / scale
                yield [
                    entry["folder"],
                    y,
                    x,
                    *address(a, y, x - 1),
                    *address(b, y, x),
                    *np.round(xyz.astype(float).ravel(), 4),
                ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--all", action="store_true", help="Include every crossing quad")
    args = cli.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "segment",
            "row",
            "column",
            "left",
            "r1",
            "c1",
            "right",
            "r2",
            "c2",
            "x1",
            "y1",
            "z1",
            "x2",
            "y2",
            "z2",
        ]
    )
    writer.writerows(seams(args.folder, args.all))
