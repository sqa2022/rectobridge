"""Blind single-edge and single-point reconstruction in eight withheld scrolls."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ct_test import audit
from edge_data import examples
from march import grow, load
from point import unfold
from prepare import Volume
from relax import settle
from scan import Window
from unroll import pixels


def edge_fits(source, initial, weights):
    # Deliberately choose the entire search box from the given edge.
    low = initial.min((0, 1)) - 160
    high = initial.max((0, 1)) + 160
    scan = Window(source, low, high)
    seed = scan.local(initial)
    return {
        m: scan.world(grow(scan, seed, 64, weights, method=m))
        for m in ("straight", "tensor", "model")
    }


def point_fits(source, point, weights, radius):
    padding = radius * 4 + 25
    scan = Window(source, point - padding, point + padding)
    p = scan.local(point)
    out = {
        m: unfold(scan, p, radius, weights, method=m)
        for m in ("straight", "tensor", "model")
    }
    fixed = np.zeros(out["model"].shape[:2], bool)
    fixed[radius, radius] = True
    out["settled"] = settle(scan, out["model"], weights, fixed, passes=2, screen=0.03)
    return {m: scan.world(g) for m, g in out.items()}


def point_scores(truth, seed, mesh, radius):
    r = np.linalg.norm(truth - seed, axis=2)
    chosen = (r >= 8) & (r <= radius * 2) & (truth[:, :, 2] > 0)
    dense, _, ok = pixels(mesh)
    d = cKDTree(dense[ok]).query(truth[chosen])[0]
    lengths = np.concatenate(
        [np.linalg.norm(np.diff(mesh, axis=k), axis=-1).ravel() for k in (0, 1)]
    )
    return (
        len(d),
        d.mean(),
        (d <= 2).mean(),
        (d > 5).mean(),
        np.percentile(d, 95),
        np.mean((lengths < 1.0) | (lengths > 3.0)),
    )


def evaluate(row, grid, cache, weights):
    source = Volume(row["scan"], row["scroll"], cache)
    # Only eight columns for edge growth. Only one xyz for point growth.
    edge = edge_fits(source, grid[:, 16:24].copy(), weights)
    seed = grid[24, 56].copy()
    point = point_fits(source, seed, weights, 20)
    for name, g in edge.items():
        yield ("edge", name, 48 * 64, *audit(grid[:, 24:88], g), None)
    for name, g in point.items():
        count, mean, close, far, p95, extreme = point_scores(grid, seed, g, 20)
        yield ("point", name, count, mean, close, far, p95, None, None, extreme)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strips", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    weights = load()
    header = [
        "scroll",
        "id",
        "input",
        "method",
        "count",
        "distance",
        "within2",
        "over5",
        "p95",
        "normal",
        "reversed",
        "extreme_edges",
    ]
    with args.out.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in examples(args.strips):
            if r["split"] != "test":
                continue
            grid = np.load(args.strips / (r["id"] + ".npy"))
            for values in evaluate(r, grid, args.cache, weights):
                writer.writerow(
                    [
                        r["scroll"],
                        r["id"],
                        *values[:3],
                        *[
                            round(float(v), 7) if v is not None else ""
                            for v in values[3:]
                        ],
                    ]
                )
            f.flush()
            print(r["id"], flush=True)


if __name__ == "__main__":
    main()
