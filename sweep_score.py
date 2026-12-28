"""Compare independent PHerc0139 charts and order-filtered panels against the same points."""

import argparse
from itertools import pairwise
from pathlib import Path

from mates import table
from radial import Patch, sheets
from radial_audit import Distances, points, refs


def measure(index, archive, z_min, z_max):
    index.reset()
    for j, (grid, _, p) in enumerate(sheets(archive, allow_strips=True)):
        if grid.voxel_um != 9.362:
            raise ValueError("Expected the July 2025 PHerc0139 scan")
        # Crop to the z extent of the queries plus the distance cutoff. Keep
        # one row of shared vertices between processing slabs.
        lo = max(0, int((z_min - grid.first_z - 8) // grid.dz) - p.row)
        hi = min(len(p.radius), int((z_max - grid.first_z + 8) // grid.dz) + 2 - p.row)
        for start in range(lo, hi - 1, 96):
            block = p.radius[start : min(hi, start + 97)]
            index.update(Patch(p.row + start, p.column, block).xyz(grid), j)
    return index.d2


def score(scans, library, folder):
    queries, cuts = points(refs(folder))
    z_min, z_max = queries[:, 2].min(), queries[:, 2].max()
    rows = [
        {"winding": i + 23, "points": b - a} for i, (a, b) in enumerate(pairwise(cuts))
    ]
    with Distances(library, queries) as index:
        for tag, path in scans:
            d = measure(index, path, z_min, z_max)
            for row, (a, b) in zip(rows, pairwise(cuts), strict=True):
                for tol in (1, 2, 3, 6):
                    row[tag + str(tol)] = int((d[a:b] <= tol**2).sum())
            print(tag, int((d <= 9).sum()), len(d), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("library", "refs", "output", "charts", "ordered"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    table(
        a.output,
        score([("chart", a.charts), ("ordered", a.ordered)], a.library, a.refs),
    )
