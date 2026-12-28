"""Match successive height windows and give each angular row a single owner."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

from height import DEPTH, GRID, OVERLAP, RADII, SHAPE, STEP
from height_refine import HIGH, LOW
from mates import table
from radial import Patch, area_cm2, connected, credit, save, sheets

STRIDE = STEP // 2
WIDTH = GRID.angles


def window(folder, i, refined=None):
    use_native = refined is not None and LOW < i < HIGH - 1
    path = (refined if use_native else folder) / f"window-{i:02d}.zip"
    start = i * STEP - (OVERLAP if i else 0)
    stop = min(SHAPE[0], (i + 1) * STEP + OVERLAP)
    with ZipFile(path) as z:
        src = json.loads(z.read("index.json"))["source"]
        if (
            src["scan"] != credit()["scan"]
            or src["window"] != i
            or src["z_stop"] != 4 * stop
            or src.get("native") != ("radial-blocks.csv" if use_native else None)
        ):
            raise ValueError("Inconsistent scan or window")
    out = []
    for grid, _, p in sheets(path):
        if (
            grid.first_z != start * 4
            or grid.dz != GRID.dz
            or grid.angles != WIDTH
            or grid.cx != GRID.cx
            or grid.cy != GRID.cy
            or grid.voxel_um != GRID.voxel_um
            or p.row + len(p.radius) > (stop - start) // 2
            or p.radius.max() > 8 * RADII
        ):
            raise ValueError("Unexpected sampling grid")
        p.row += start // 2
        out.append(p)
    return out


def border(p, cut):
    """Index shared samples outside the five central rows in four-voxel bins."""
    start = max(0, cut - OVERLAP // 2 - p.row)
    stop = min(len(p.radius), cut + OVERLAP // 2 - p.row)
    if stop <= start:
        return None
    a = p.radius[start:stop]
    i, j = np.nonzero(a)
    y = i + start + p.row - cut
    outer = abs(y) > 2
    return (
        y[outer] + OVERLAP // 2,
        j[outer] + p.column,
        (a[i[outer], j[outer]].astype(int) + 16) // 32,
    )


def proposals(left, right, cut):
    if not left or not right:
        return
    bins = np.zeros((OVERLAP, WIDTH, RADII // 4 + 1), "i4")
    for i, a in enumerate(left):
        ids = border(a, cut)
        if ids is not None:
            bins[ids] = i + 1
    votes = np.zeros((len(left), len(right)), "i4")
    for j, b in enumerate(right):
        ids = border(b, cut)
        if ids is not None:
            votes[:, j] = np.bincount(bins[ids], minlength=len(left) + 1)[1:]
    votes[votes < 96] = 0
    for i, j in zip(*linear_sum_assignment(votes, maximize=True), strict=True):
        if votes[i, j]:
            yield int(i), int(j), int(votes[i, j])


def inspection(a, b, cut):
    """Score the five rows withheld from assignment and inspect the actual cut."""
    lo = max(a.column, b.column)
    hi = min(a.column + a.radius.shape[1], b.column + b.radius.shape[1])

    def middle(p):
        xy = np.zeros((5, max(0, hi - lo)), int)
        if hi > lo:
            rows = cut + np.arange(-2, 3) - p.row
            valid = (rows >= 0) & (rows < len(p.radius))
            xy[valid] = p.radius[rows[valid], lo - p.column : hi - p.column]
        return xy

    x, y = middle(a), middle(b)
    both = (x > 0) & (y > 0)
    agree = both & (abs(x - y) <= 16)
    support = agree[1] & agree[2]
    count = int((support[:-1] & support[1:]).sum())
    bad = int((both & (abs(x - y) > 48)).sum())
    # The last row from the upper window and first from the lower window
    # must also respect the same edge cap as a single radial chart.
    jump = (x[1] > 0) & (y[2] > 0) & (abs(x[1] - y[2]) > 144)
    kept = count >= 6 and agree.sum() >= 0.94 * both.sum() and not (jump.any() or bad)
    return {
        "shared": int(both.sum()),
        "agree2": int(agree.sum()),
        "over6": bad,
        "crossing_faces": count,
        "accepted": int(kept),
    }


def assign(folder, refined=None):
    left = window(folder, 0, refined)
    for t in range(1, DEPTH):
        right = window(folder, t, refined)
        for i, j, n in proposals(left, right, STRIDE * t):
            yield {
                "window": t,
                "top": i,
                "bottom": j,
                "votes": n,
                **inspection(left[i], right[j], STRIDE * t),
            }
        left = right


def crop(p, i):
    lo = max(p.row, i * STRIDE)
    hi = min(p.row + len(p.radius), (i + 1) * STRIDE)
    if hi <= lo:
        return None
    data = p.radius[lo - p.row : hi - p.row]
    if not (data > 0).any():
        return None
    return Patch(lo, p.column, data.copy())


def stack(a, b):
    """Concatenate disjoint row ranges. Never average or fill a missing sample."""
    if a.row + len(a.radius) != b.row:
        raise ValueError("Expected adjacent rows")
    x = min(a.column, b.column)
    width = max(p.column + p.radius.shape[1] for p in (a, b)) - x
    data = np.zeros((len(a.radius) + len(b.radius), width), "u2")
    for p in (a, b):
        y, c = p.row - a.row, p.column - x
        data[y : y + len(p.radius), c : c + p.radius.shape[1]] = p.radius
    return Patch(a.row, x, data)


def finish(p):
    field = np.where(p.radius > 0, p.radius.astype("f"), np.nan)
    for i, j, data in connected(field):
        q = Patch(p.row + i, p.column + j, data.astype("u2"))
        area = area_cm2(q.xyz(GRID), GRID.voxel_um)
        if area >= 0.12:
            yield q, area


def assemble(folder, rows, refined=None):
    active = {}
    for i in range(DEPTH):
        links = {
            r["bottom"]: r["top"] for r in rows if r["accepted"] and r["window"] == i
        }
        current = {}
        for j, p in enumerate(window(folder, i, refined)):
            q = crop(p, i)
            if q is None:
                continue
            current[j] = stack(active.pop(links[j]), q) if j in links else q
        for p in active.values():
            yield from finish(p)
        active = current
    for p in active.values():
        yield from finish(p)


def run(folder, out, refined=None):
    rows = list(assign(folder, refined))
    out.mkdir(exist_ok=False, parents=True)
    table(out / "connections.csv", rows)
    src = {
        **credit(),
        "level": 2,
        "windows": DEPTH,
        "blocks": "height-inputs.csv",
        "changes": "Bilinear polar sampling of the M7 volume, overlapping height windows, matched and trimmed at 96-row intervals.",
    }
    if refined is not None:
        src["native"] = "radial-blocks.csv"
        src["changes"] += (
            " Used nearest original-resolution samples where available before tracing."
        )
    data = save(out / "joined.zip", GRID, assemble(folder, rows, refined), src)
    print(len(rows), sum(r["accepted"] for r in rows), len(data["sheets"]), data["cm2"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("windows", type=Path)
    cli.add_argument("result", type=Path)
    cli.add_argument("--refined", type=Path)
    args = cli.parse_args()
    run(args.windows, args.result, args.refined)
