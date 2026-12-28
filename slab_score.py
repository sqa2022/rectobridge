"""Evaluate connected charts on exactly the same ATLAS sample points."""

import argparse
import json
from pathlib import Path

import numpy as np

from mates import table
from prepare import index
from slab import STEP, sheets


def references(folder, entries, region):
    lo = np.array(region["zyx"])[::-1] * 768
    hi = lo + np.array(region["blocks"])[::-1] * 768
    for entry in entries:
        if (
            entry["scroll"] != region["scroll"]
            or entry["scan"].split("/")[-2].split("-")[0] != region["scan"]
        ):
            continue
        grid = np.load(folder / (entry["id"] + ".npy"))
        if not (grid.shape == (48, 112, 3) and np.isfinite(grid).all()):
            raise ValueError("Expected an intact ATLAS strip")
        if (
            grid.min(axis=(0, 1)).min() < 0
            or (grid < lo + 8).any()
            or (grid >= hi - 8).any()
        ):
            continue
        unit = np.cross(*np.gradient(grid, axis=(0, 1)))
        unit /= np.linalg.norm(unit, axis=2, keepdims=True).clip(1.0e-6)
        yield (
            entry["id"],
            (grid[1::4, 1::4] - lo).reshape(-1, 3),
            unit[1::4, 1::4].reshape(-1, 3),
        )


def intersection(sheet, points, normals):
    """Intersect along the chart axis and test the local tangent agreement."""
    axis = sheet.axis
    i = points[:, 2] / STEP - sheet.row
    j = points[:, 1 - axis] / STEP - sheet.column
    field = sheet.depth
    k = np.flatnonzero(
        (i >= 0) & (j >= 0) & (i < field.shape[0] - 1) & (j < field.shape[1] - 1)
    )
    y, x = i[k].astype(int), j[k].astype(int)
    a, b, c, d = field[y, x], field[y + 1, x], field[y, x + 1], field[y + 1, x + 1]
    face = (a > 0) & (b > 0) & (c > 0) & (d > 0)
    u, v = i[k] - y, j[k] - x
    top = a + v * (c - a)
    bottom = b + v * (d - b)
    depth = top + u * (bottom - top)
    dz = (bottom - top) / STEP
    dc = ((1 - u) * (c - a) + u * (d - b)) / STEP
    scale = np.sqrt(1 + dz**2 + dc**2)
    cosine = (
        abs(normals[k, axis] - normals[k, 1 - axis] * dc - normals[k, 2] * dz) / scale
    )
    delta = abs(points[k, axis] - depth)
    valid = face & (cosine >= 0.85) & (delta <= 8)
    return k[valid], (delta / scale)[valid]


def evaluate(path, reference):
    if not reference:
        return
    ids, p, n = zip(*reference, strict=True)
    count = len(ids)
    xyz = np.concatenate(p)
    unit = np.concatenate(n)
    boxes = np.asarray(p)
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    step = len(p[0])
    best = np.full(len(xyz), np.inf)
    large = best.copy()
    one = np.zeros(count, int)
    for _, _, s in sheets(path):
        if not s.depth.any():
            continue
        d = s.depth[s.depth > 0]
        xyz0 = np.array([s.column * STEP, s.column * STEP, s.row * STEP], float)
        xyz0[s.axis] = d.min()
        xyz1 = xyz0.copy()
        xyz1[s.axis] = d.max()
        xyz1[1 - s.axis] += (s.depth.shape[1] - 1) * STEP
        xyz1[2] += (s.depth.shape[0] - 1) * STEP
        matches = np.flatnonzero(np.all((high >= xyz0 - 8) & (low <= xyz1 + 8), axis=1))
        q = (matches[:, None] * step + np.arange(step)).ravel()
        if not q.size:
            continue
        rows, distance = intersection(s, xyz[q], unit[q])
        idx = q[rows]
        best[idx] = np.minimum(best[idx], distance)
        if s.area >= 0.3:
            large[idx] = np.minimum(large[idx], distance)
        one = np.maximum(one, np.bincount(idx[distance <= 3] // step, minlength=count))
    for i, name in enumerate(ids):
        rows = slice(i * step, (i + 1) * step)
        error = best[rows]
        yield {
            "id": name,
            "n": step,
            "at2": int((error <= 2).sum()),
            "at3": int((error <= 3).sum()),
            "at6": int((error <= 6).sum()),
            "large3": int((large[rows] <= 3).sum()),
            "single3": int(one[i]),
        }


def run(folder, boxes, out):
    entries = index(folder)
    results = []
    for f in sorted(boxes.glob("*.zip")):
        from zipfile import ZipFile

        with ZipFile(f) as z:
            row = json.loads(z.read("index.json"))["source"]
        refs = list(references(folder, entries, row))
        results.extend(evaluate(f, refs))
        print(f.stem, len(refs), flush=True)
    table(out, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("strips", type=Path)
    cli.add_argument("boxes", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.strips, args.boxes, args.out)
