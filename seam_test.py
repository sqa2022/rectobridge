"""Reproduce chart continuation errors with the published local correspondences."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

from mates import table
from registration import Chart, OffsetChart, anchor, supported

ROOT = Path(__file__).parent / "results"


def visible(points, shape):
    # Hide the side toward the middle of the donor chart.
    center = points.mean(0)
    direction = (np.array(shape) - 1) * 0.5 - center
    if np.linalg.norm(direction) < 1:
        direction = np.array([0.0, 1.0])
    distance = (points - center) @ direction
    return distance < np.quantile(distance, 0.7)


def tail(points, name):
    # One of four chart edges per pair, predetermined by the ordered IDs.
    code = hashlib.sha256(name.encode()).digest()[0]
    scores = points[:, code % 2] * (1 if code & 2 else -1)
    return scores < np.quantile(scores, 0.75)


def thin_plate(x, y, q, step):
    # Bound memory by averaging matches in each tile before fitting a spline.
    _, ids = np.unique(np.floor(x / step).astype(int), axis=0, return_inverse=True)
    n = np.bincount(ids)

    def pool(a):
        return np.column_stack([np.bincount(ids, weights=v) / n for v in a.T])

    return RBFInterpolator(pool(x), pool(y), kernel="thin_plate_spline", smoothing=0)(q)


def methods(x, y, q, shape, offset=False):
    if offset:
        yield "lattice", Chart(x, y, shape)(q)
        yield "offset", OffsetChart(x, y, shape)(q)
        return
    rot, t = anchor(x, y)
    yield "rigid", q @ rot + t
    affine = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
    yield "affine", np.column_stack([q, np.ones(len(q))]) @ affine
    yield "spline12", thin_plate(x, y, q, 12)
    yield "spline8", thin_plate(x, y, q, 8)
    yield "lattice", Chart(x, y, shape)(q)


def collect(folder, source, out):
    """Package both directions in one archive without copying the full meshes."""
    with source.open() as f:
        rows = list(csv.DictReader(f))
    pairs = {}
    for i in range(len(rows)):
        with np.load(folder / f"{i}.npz") as pack:
            pairs[f"c{i}"] = pack["xy"]
            pairs[f"d{i}"] = pack["shapes"]
    with out.open("xb") as f:
        np.savez_compressed(f, **pairs)


def inputs(source, archive):
    with source.open() as f:
        rows = list(csv.DictReader(f))
    with np.load(archive) as pack:
        for i, row in enumerate(rows):
            c = pack[f"c{i}"].astype(float)
            if not supported(c[:, :2]):
                continue
            yield i, row, c, pack[f"d{i}"]


def evaluate(source, archive, out, offset=False):
    rows = []
    for i, r, c, d in inputs(source, archive):
        for split in ["forward", "reverse"]:
            if split == "forward":
                x, y, shape = c[:, :2], c[:, 2:4], d[1]
                train = visible(x, shape)
            else:
                x, y, shape = c[:, 2:4], c[:, :2], d[0]
                train = tail(x, r["a"] + " " + r["b"])
            for name, pred in methods(x[train], y[train], x[~train], shape, offset):
                err = np.linalg.norm(pred - y[~train], axis=1)
                rows.append(
                    {
                        "pair": i,
                        "scroll": r["a"].split("-")[0],
                        "split": split,
                        "method": name,
                        "seen": int(train.sum()),
                        "hidden": len(err),
                        "error": err.mean(),
                        "within1": (err <= 1).mean(),
                        "within2": (err <= 2).mean(),
                        "over5": (err > 5).mean(),
                        "p95": np.percentile(err, 95),
                    }
                )
        if i % 50 == 0:
            print(i, flush=True)
    table(out, rows)


def summary(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for split in ("forward", "reverse"):
        for model in dict.fromkeys(row["method"] for row in rows):
            group = [r for r in rows if r["split"] == split and r["method"] == model]
            print(
                split,
                model,
                len(group),
                sum(int(r["hidden"]) for r in group),
                *[
                    round(float(np.mean([float(r[k]) for r in group])), 5)
                    for k in ("error", "within1", "within2", "over5", "p95")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=Path, default=ROOT / "seam-pairs.csv")
    p.add_argument("--archive", type=Path, default=ROOT / "seam-contacts.npz")
    p.add_argument("--collect", type=Path)
    p.add_argument("--offset", action="store_true", help="Compare both lattices")
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.pairs, args.archive)
    evaluate(args.pairs, args.archive, args.output, args.offset)
    summary(args.output)
