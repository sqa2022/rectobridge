"""Measure how much registered paper one or two automatically chosen strips cover."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from helix import ARCHIVE
from mates import table
from radial import Patch, sheets
from radial_audit import Distances, points, refs
from reach import ROOT, TARGET, strips


def turns(grid, p):
    """Assign each cell to the turn of its left edge, including the wrap."""
    w = grid.angles
    end = p.column + p.radius.shape[1] - 1
    start = p.column
    while start < end:
        k = start // w
        stop = min((k + 1) * w, end)
        sub = p.radius[:, start - p.column : stop - p.column + 1]
        yield k, Patch(p.row, start, sub).xyz(grid)
        start = stop


def overlaps(xyz, cuts, folder, library, rows):
    owner = np.repeat(np.arange(23, 23 + len(rows), dtype="i4"), np.diff(cuts))
    with Distances(library, xyz, owner) as index:
        for i, g in refs(folder):
            index.update(g, i)
        for row, (a, b) in zip(rows, pairwise(cuts), strict=True):
            near = index.d2[a:b] <= 9
            counts = np.bincount(index.nearest[a:b][near], minlength=60)
            row["other3"] = int(near.sum())
            row["other1"] = int((index.d2[a:b] <= 1).sum())
            row["nearest_other"] = int(counts.argmax())
            row["nearest_other_hits"] = int(counts.max())
        return index.d2 > 9


def compare(archive, folder, library):
    xyz, cuts = points(refs(folder))
    rows = [
        {"winding": i + 23, "vertices": b - a}
        for i, (a, b) in enumerate(pairwise(cuts))
    ]
    baseline = ((TARGET, p) for p in strips(ARCHIVE, ROOT / "roll-strips.csv"))
    current = ((g, p) for g, _, p in sheets(archive, allow_strips=True))
    single = overlaps(xyz, cuts, folder, library, rows)
    shifts = []
    with Distances(library, xyz) as index:
        for method, patches in (("roll", baseline), ("helix", current)):
            index.reset()
            for i, (grid, p) in enumerate(patches):
                for k, v in turns(grid, p):
                    index.update(v, i * 128 + k)
                if i > 1:
                    continue
                for row, (a, b) in zip(rows, pairwise(cuts), strict=True):
                    for tol in (3, 6):
                        ok = index.d2[a:b] <= tol**2
                        row[f"{method}{i + 1}_near{tol}"] = int(ok.sum())
                    if method == "helix" and i == 1:
                        mask = index.d2[a:b] <= 9
                        shifts.append(
                            (
                                index.nearest[a:b][mask] % 128 - row["winding"],
                                single[a:b][mask],
                            )
                        )
            for row, (a, b) in zip(rows, pairwise(cuts), strict=True):
                for tol in (3, 6):
                    row[f"{method}_near{tol}"] = int((index.d2[a:b] <= tol**2).sum())
    # One fixed angular cut can split a registered winding over two turns.
    # Estimate a single common offset on all hits, without relabelling pieces.
    counts = np.bincount(np.concatenate([x for x, _ in shifts]) + 128, minlength=256)
    offset = int((counts[:-1] + counts[1:]).argmax()) - 128
    for row, (x, only) in zip(rows, shifts, strict=True):
        turn = row["winding"] + offset
        row["first_turn"] = turn
        row["first_hits"] = int((x == offset).sum())
        row["second_hits"] = int((x == offset + 1).sum())
        row["outside"] = len(x) - row["first_hits"] - row["second_hits"]
        row["unique_hits"] = int(only.sum())
        row["outside_unique"] = int((only & (x != offset) & (x != offset + 1)).sum())
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "refs", "library", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = compare(args.archive, args.refs, args.library)
    table(args.output, rows)
    print(
        {
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k not in ("winding", "first_turn", "nearest_other")
        }
    )
