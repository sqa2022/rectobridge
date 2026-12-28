"""Score seed-free charts against the interior of ATLAS strips in CT crops."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter1d, minimum_filter1d

from mates import table
from radial import Kernels
from slab import consolidate, save, trace
from slab_score import intersection
from tissue import examples, load, predict


def reference(grid):
    unit = np.cross(*np.gradient(grid, axis=(0, 1)))
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True).clip(1.0e-6)
    interior = ((grid >= 10) & (grid < 118)).all(-1)
    return grid[interior], unit[interior]


def coverage(grid, items):
    points, normals = reference(grid)
    best = np.full(len(points), np.inf)
    largest = 0
    for chart in items:
        k, err = intersection(chart, points, normals)
        best[k] = np.minimum(best[k], err)
        largest = max(largest, int((err <= 3).sum()))
    return {
        "n": len(points),
        "at2": int((best <= 2).sum()),
        "at3": int((best <= 3).sum()),
        "at6": int((best <= 6).sum()),
        "one3": largest,
    }


def charts(v, valid, pitch, kernel, threshold=0.14):
    """Track near maxima relative to the range on the same ray."""
    v = gaussian_filter(v, 0.65)
    parts = []
    for axis in (0, 1):
        hi = maximum_filter1d(v, 7, axis=2 - axis)
        lo = minimum_filter1d(v, 7, axis=2 - axis)
        good = (
            (v >= hi - (hi - lo) * threshold) & valid & (v > 0.22) & (hi - lo > 0.009)
        )
        region = tuple(slice(0, n // 4 * 4) for n in v.shape)
        parts.extend(trace(good[region], axis, pitch, kernel, 0.00065, 100, 2))
    return list(consolidate(parts, np.array(v.shape) // 4 * 2, pitch, 0.00065))


def run(args):
    import torch

    torch.set_num_threads(4)
    model = load(args.model)
    kernel = Kernels(args.library)
    rows = []
    args.out.mkdir(exist_ok=False)
    for r, o, g, x, m in examples(args.strips, args.cache, args.split, args.fetch):
        prediction = predict(model, x)
        for cut in args.cut:
            pitch = float(r["voxel_um"])
            items = charts(prediction, m, pitch, kernel, cut)
            score = coverage(g, items)
            rows.append(
                dict(
                    id=r["id"],
                    split=r["split"],
                    threshold=cut,
                    charts=len(items),
                    cm2=sum(s.area for s in items),
                    **score,
                )
            )
            if len(args.cut) == 1:
                save(
                    args.out / (r["id"] + ".zip"),
                    o[::-1],
                    items,
                    dict(r, model="tissue", threshold=cut),
                )
        if len(rows) % 10 == 0:
            print(r["id"], len(rows), flush=True)
    table(args.out / "scores.csv", rows)
    for cut in args.cut:
        group = [r for r in rows if r["threshold"] == cut]
        print(
            cut,
            len(group),
            *[
                round(np.mean([r[k] / r["n"] for r in group]), 4)
                for k in ("at2", "at3", "at6", "one3")
            ],
            round(np.mean([r["charts"] for r in group]), 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "library", "strips", "cache", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--cut", nargs="+", type=float, default=[0.14])
    p.add_argument("--split", nargs="+", default=["val"])
    p.add_argument("--fetch", action="store_true")
    run(p.parse_args())
