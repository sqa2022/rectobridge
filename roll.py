"""Match the two free angular edges of a radial sweep and assemble continuations."""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from mates import table
from radial import Patch, area_cm2, connected, credit, sheets
from repair import write_mesh


@dataclass
class Rim:
    key: int
    profile: np.ndarray


def rims(items, cut):
    """Keep three samples on each side of a cut. Zero radii are missing."""
    h = max(p.row + len(p.radius) for _, _, p in items)
    left, right = [], []
    for i, (g, _, p) in enumerate(items):
        lo = p.column
        hi = lo + p.radius.shape[1]
        for side, start, direction in (
            (left, (cut - 1) % g.angles, -1),
            (right, cut % g.angles, 1),
        ):
            cols = start + np.arange(3) * direction
            if cols.min() < lo or cols.max() >= hi:
                continue
            data = np.zeros((h, 3), "f")
            data[p.row : p.row + len(p.radius)] = p.radius[:, cols - lo] / 8
            data[data == 0] = np.nan
            if np.isfinite(data[:, :2]).all(1).sum() >= 18:
                side.append(Rim(i, data))
    return left, right


def agreement(a, b):
    """Require both tangent extrapolations to agree with the observed gap."""
    delta = b[:, 0] - a[:, 0]
    bend = np.maximum(
        abs(delta - (a[:, 0] - a[:, 1])), abs(delta - (b[:, 1] - b[:, 0]))
    )
    return (abs(delta) <= 12) & (bend < 4)


def extent(rim):
    radius = rim.profile[:, 0]
    live = np.flatnonzero(np.isfinite(radius))
    if not len(live):
        return 0, 0, 0, 0
    return (
        int(live[0]),
        int(live[-1]) + 1,
        float(radius[live].min()),
        float(radius[live].max()),
    )


def evidence(left, right):
    weights = np.zeros((len(left), len(right)), int)
    intervals = [extent(b) for b in right]
    for i, a in enumerate(left):
        top, bottom, low, high = extent(a)
        for j, (start, stop, r0, r1) in enumerate(intervals):
            # Sixteen adjacent edges need at least seventeen common samples.
            lo, hi = max(start, top), min(stop, bottom)
            if hi - lo < 17 or low - r1 > 12 or r0 - high > 12:
                continue
            p, q = a.profile[lo:hi], right[j].profile[lo:hi]
            valid = agreement(p, q)
            both = np.isfinite(p[:, 0] + q[:, 0]).sum()
            length = int((valid[1:] & valid[:-1]).sum())
            if length >= 16 and valid.sum() >= 0.75 * both:
                weights[i, j] = length
    return weights


def matches(left, right):
    weights = evidence(left, right)
    for i, j in zip(*linear_sum_assignment(weights, maximize=True), strict=True):
        if weights[i, j]:
            yield left[i], right[j], int(weights[i, j])


def paths(links):
    """One successor and one predecessor. Leave the weakest edge of a cycle open."""
    succ = {}
    for a, b, _ in sorted(links, key=lambda t: -t[2]):
        if a.key in succ:
            raise ValueError("Repeated left rim")
        k = b.key
        while k in succ:
            k = succ[k]
        if k != a.key:
            succ[a.key] = b.key
    for i in sorted(set(succ) - set(succ.values())):
        group = [i]
        while i in succ:
            i = succ[i]
            group.append(i)
        yield group


def merge(items, indices):
    """Keep acquired vertices only. Cut unsupported quads across each boundary."""
    grid = items[0][0]
    parts = [items[i][2] for i in indices]
    lo = min(p.row for p in parts)
    hi = max(p.row + len(p.radius) for p in parts)
    start = parts[0].column
    w = (
        (len(parts) - 1) * grid.angles
        + parts[-1].column
        + parts[-1].radius.shape[1]
        - start
    )
    if (hi - lo) * w > 12_000_000:
        raise ValueError("Split long strips")
    data = np.zeros((hi - lo, w), "u2")
    for j, p in enumerate(parts):
        col = j * grid.angles + p.column - start
        data[p.row - lo : p.row - lo + len(p.radius), col : col + p.radius.shape[1]] = (
            p.radius
        )
    for n in range(1, len(parts)):
        x = n * grid.angles - start
        sides = data[:, x - 2 : x + 2].astype("f") / 8
        sides[sides == 0] = np.nan
        support = agreement(sides[:, 1::-1], sides[:, 2:])
        data[~support & (data[:, x - 1] > 0), x] = 0
    for di, dj, component in connected(np.where(data > 0, data, np.nan)):
        width = component.shape[1]
        left = (start + dj) // grid.angles
        right = (start + dj + width - 1) // grid.angles
        if left == right:
            continue
        patch = Patch(lo + di, start + dj, component.astype("u2"))
        yield patch, indices[left : right + 1]


def control(items):
    for cut in (96, 192, 288, 384, 480, 576, 672):
        left, right = rims(items, cut)
        possible = len({a.key for a in left} & {b.key for b in right})
        selected = list(matches(left, right[::-1]))
        correct = sum(a.key == b.key for a, b, _ in selected)
        yield {
            "cut": cut,
            "left": len(left),
            "right": len(right),
            "both": possible,
            "selected": len(selected),
            "correct": correct,
            "other": len(selected) - correct,
        }


def run(archive, dest, export=0):
    items = list(sheets(archive))
    grid = items[0][0]
    dest.mkdir(exist_ok=False, parents=True)
    table(dest / "control.csv", list(control(items)))
    links = list(matches(*rims(items, 0)))
    routes = list(paths(links))
    keep = {(a, b) for seq in routes for a, b in itertools.pairwise(seq)}
    table(
        dest / "contacts.csv",
        [
            {
                "left": a.key,
                "right": b.key,
                "faces": n,
                "accepted": int((a.key, b.key) in keep),
            }
            for a, b, n in links
        ],
    )
    parts = []
    for seq in routes:
        for patch, ids in merge(items, seq):
            area = area_cm2(patch.xyz(grid), grid.voxel_um)
            parts.append((area, patch, ids))
    rows = []
    for j, (area, p, ids) in enumerate(sorted(parts, key=lambda t: -t[0])):
        name = f"strip-{j:03d}"
        meta = {
            "name": name,
            "charts": " ".join(map(str, ids)),
            "n": len(ids),
            "cm2": area,
            "vertices": int(np.count_nonzero(p.radius)),
            "row": p.row,
            "column": p.column,
            "height": p.radius.shape[0],
            "width": p.radius.shape[1],
            "turns": p.radius.shape[1] / grid.angles,
        }
        rows.append(meta)
        if j < export:
            segment = dest / (name + ".tifxyz")
            write_mesh(segment, p.xyz(grid), scale=1 / grid.dz)
            src = credit()
            src.update(
                changes="Radial M7 contours, matched angular boundaries, cut unsupported connections.",
                strip=meta,
            )
            (segment / "source.json").write_text(json.dumps(src, indent=2) + "\n")
    if rows:
        table(dest / "strips.csv", rows)
    print(
        len(links),
        len(keep),
        len(parts),
        round(sum(a for a, _, _ in parts), 2),
        flush=True,
    )
    if rows:
        print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--export", type=int, default=0)
    args = p.parse_args()
    run(args.archive, args.dest, args.export)
