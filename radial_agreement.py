"""Check the isolated patches against VOLUTA turns 043–050 only after extraction."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import tifffile

from radial import credit, save, sheets
from radial_audit import Distances, charts, points, subpatches, write
from turn_test import reference


def voluta(root, i, strict):
    name = f"PHerc0139_t{i:03d}"
    g = reference(root, name)
    invalid = (g <= 0).any(2) | ~np.isfinite(g).all(2)
    if strict:
        mark = tifffile.imread(root / name / "mark.tif")
        if mark.shape != invalid.shape:
            raise ValueError("Missing quality map")
        invalid |= mark != 1
    g[invalid] = -1
    return g


def agreed(archive, keep, cuts, rows):
    for j, sub, area in subpatches(archive, keep, cuts):
        rows.append(
            {
                "id": len(rows),
                "isolated_id": j,
                "vertices": int(np.count_nonzero(sub.radius)),
                "cm2": area,
            }
        )
        yield sub, area


def check(library, archive, turns, dest):
    queries, cuts = points(charts(archive))
    with Distances(library, queries) as index:
        for i in range(43, 51):
            index.update(voluta(turns, i, False), i)
        broad = index.d2 <= 9
        index.reset()
        for i in range(43, 51):
            index.update(voluta(turns, i, True), i)
    keep = index.d2 <= 9
    if (keep & ~broad).any():
        raise ValueError("Strict matches must also pass the broad check")
    rows = []
    for j, (a, b) in enumerate(itertools.pairwise(cuts)):
        matches = index.nearest[a:b][keep[a:b]]
        rows.append(
            {
                "isolated_id": j,
                "vertices": b - a,
                "within3": int(broad[a:b].sum()),
                "within3_mark1": len(matches),
                "primary_turn": int(np.bincount(matches).argmax())
                if len(matches)
                else -1,
            }
        )
    write(dest / "radial-agreement.csv", rows)
    records = []
    grid, _, _ = next(sheets(archive))
    source = {
        **credit(),
        "parent": archive.name,
        "screen": "All vertices within 3 voxels of a VOLUTA 043-050 face with four mark-1 corners",
        "comparison": "VOLUTA v1.1 by AndreasHad04 and the Vesuvius Challenge, https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac, CC BY-NC 4.0",
    }
    meta = save(
        dest / "radial-agreed.zip", grid, agreed(archive, keep, cuts, records), source
    )
    if records:
        write(dest / "radial-agreed.csv", records)
    print("Vertices", len(queries), int(broad.sum()), int(keep.sum()))
    print("Components", len(records), meta["cm2"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("turns", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--library", type=Path, required=True)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    check(args.library, args.archive, args.turns, args.dest)
