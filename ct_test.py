"""Evaluate the first N eligible CT windows per unseen scroll in hash order."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from atlas import DEV, TEST
from bridge import banks, frame
from fit import measures, natural, smooth_cubic
from geometry import predict
from refine import solve

METHODS = ("chord", "cubic", "smooth", "natural", "bridge", "profiles", "flow")


def predict_all(grid, image, weights):
    left, right = banks(grid)
    line, centre, _ = frame(left, right, 64)
    cubic = centre[:, 8:-8]
    return {
        "chord": line,
        "cubic": cubic,
        "smooth": smooth_cubic(line, cubic),
        "natural": natural(left, right, 64),
        "bridge": predict(left, right, weights),
        "profiles": solve(grid, weights, image, optical=False),
        "flow": solve(grid, weights, image),
    }


def audit(truth, points):
    def unit_normal(x):
        dv, du = np.gradient(x, axis=(0, 1))
        n = np.cross(du, dv)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    n = unit_normal(truth)
    normal_error = np.abs(np.sum((points - truth) * n, axis=-1))
    reversed_nodes = np.mean(np.sum(n * unit_normal(points), axis=-1) <= 0)
    return *measures(points, truth), normal_error.mean(), reversed_nodes


def load(folder, scrolls, count):
    for name in sorted(scrolls):
        candidates = []
        for file in folder.glob(name + "-*.npz"):
            with np.load(file) as archive:
                row = json.loads(str(archive["row"]))
                candidates.append((row["rank"], file))
        if len(candidates) < count:
            raise ValueError(f"{name} only has {len(candidates)} CT windows, need {count}")
        for _, file in sorted(candidates)[:count]:
            with np.load(file) as archive:
                yield json.loads(str(archive["row"])), archive["xyz"], archive["image"]


def evaluate(ribbons, weights, out, count, scrolls):
    stats = {}
    with out.open("w", newline="") as f:
        records = csv.writer(f)
        records.writerow(
            [
                "scroll",
                "id",
                "method",
                "mean_xyz",
                "within2",
                "over5",
                "p95_xyz",
                "mean_normal",
                "reversed",
            ]
        )
        for row, grid, image in load(ribbons, scrolls, count):
            key = row["id"]
            masked = grid.copy()
            masked[:, 24:-24] = np.nan
            solutions = predict_all(masked, image, weights)
            for method, points in solutions.items():
                values = audit(grid[:, 24:-24], points)
                stats.setdefault(method, []).append(values)
                records.writerow(
                    [row["scroll"], key, method, *[round(float(v), 7) for v in values]]
                )
    for method, values in stats.items():
        print(method, len(values), np.round(np.mean(values, axis=0), 5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ribbons", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path(__file__).with_name("bridge.npz"))
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--validation", action="store_true")
    args = p.parse_args()
    weights = np.load(args.weights)["64"]
    evaluate(args.ribbons, weights, args.out, args.count, DEV if args.validation else TEST)


if __name__ == "__main__":
    main()
