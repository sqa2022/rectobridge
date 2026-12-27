"""Train, validate, and benchmark the geometric bridge. All splits are by scroll."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from bridge import CONTEXT, banks
from geometry import Moments, baseline, predict
from prepare import index

RIDGES = (0.00001, 0.0001, 0.001, 0.01, 0.1)


def samples(path, rows, width):
    for row in rows:
        xyz = np.load(path / (row["id"] + ".npy"))
        first = (xyz.shape[1] - width) // 2
        left, right = banks(xyz, width)
        yield row, left, right, xyz[:, first : first + width]


def measures(estimate, truth):
    d = np.linalg.norm(estimate - truth, axis=-1)
    return (
        float(d.mean()),
        float(np.mean(d <= 2)),
        float(np.mean(d > 5)),
        float(np.percentile(d, 95)),
    )


def smooth_cubic(chord, cubic):
    return chord + gaussian_filter1d(cubic - chord, 6, axis=0, mode="nearest")


def natural(left, right, width):
    t = np.r_[np.arange(-CONTEXT + 1, 1), np.arange(width + 1, width + 1 + CONTEXT)]
    return CubicSpline(t, np.concatenate([left, right], axis=1), axis=1, bc_type="natural")(
        np.arange(1, width + 1)
    )


def fit(folder, rows, width):
    m = Moments()
    for _, left, right, truth in samples(folder, rows["train"], width):
        m.update(left, right, truth)
    weights = [m.solve(k) for k in RIDGES]
    errors = []
    for _, left, right, truth in samples(folder, rows["val"], width):
        errors.append(
            [np.linalg.norm(predict(left, right, w) - truth, axis=-1).mean() for w in weights]
        )
    scores = np.mean(errors, axis=0)
    choice = np.argmin(scores)
    print(
        "validation", width, dict(zip(RIDGES, scores.round(4).tolist(), strict=False)), flush=True
    )
    return weights[choice], RIDGES[choice]


def evaluate(folder, rows, weights, out):
    width = weights.shape[1]
    scores = []
    for row, left, right, truth in samples(folder, rows, width):
        line, cubic = baseline(left, right, width)
        controls = {
            "chord": line,
            "cubic": cubic,
            "smooth": smooth_cubic(line, cubic),
            "natural": natural(left, right, width),
            "bridge": predict(left, right, weights),
        }
        scores.append([measures(model, truth) for model in controls.values()])
        for name, values in zip(controls, scores[-1], strict=False):
            out.writerow([row["scroll"], row["id"], width, name, *[round(v, 7) for v in values]])
    print("test", width, list(controls), len(rows), np.mean(scores, axis=0).round(4), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--widths", nargs="+", type=int, default=[32, 64, 96])
    p.add_argument(
        "--partial", action="store_true", help="Run only the training and validation portions"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = index(args.folder)
    splits = {s: [r for r in all_rows if r["split"] == s] for s in ("train", "val", "test")}
    print({s: len(rows) for s, rows in splits.items()}, flush=True)
    if not args.partial and len({r["scroll"] for r in all_rows}) != 28:
        raise ValueError("Expected all 28 scrolls")
    models = {}
    with open(args.out / "geometry.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["scroll", "id", "width", "model", "mean_xyz", "within2", "over5", "p95_xyz"])
        for width in args.widths:
            weights, ridge = fit(args.folder, splits, width)
            models[str(width)] = weights
            models[f"ridge{width}"] = ridge
            if not args.partial:
                evaluate(args.folder, splits["test"], weights, out)
            np.savez(args.out / "bridge.npz", **models)
    (args.out / "index.json").write_text(json.dumps(all_rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
