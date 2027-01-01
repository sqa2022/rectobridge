"""Trace the largest transfer errors back to the original Sheetwalk grids."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from flank_local import predict as local
from flank_probe import shoulder
from flanks import predict_intervals
from mates import table
from overlap_inputs import decode, stream


def support(a, pitch, indices):
    width = round(8 / pitch)
    bands = (a[:, 0] // width).astype(int)
    sparse = np.zeros(len(indices), bool)
    for band in np.unique(bands[indices]):
        center = width * (band + 0.5) - 0.5
        visible = (bands % 4 != band % 4) & (abs(a[:, 0] - center) * pitch <= 15)
        sizes = [
            len(shoulder(a[visible & side], center, pitch))
            for side in (a[:, 0] < center, a[:, 0] > center)
        ]
        sparse[bands[indices] == band] = min(sizes) * pitch**2 < 1
    return sparse


def paths(grid, a, pitch, valid, geometry):
    estimate = predict_intervals(a, pitch, valid, predictor=local)
    error = np.linalg.norm(estimate - a[:, 2:4], axis=1) * pitch
    indices = np.flatnonzero(error > 3)
    start, end = a[indices, 2:4], estimate[indices]
    sparse = support(a, pitch, indices)

    # Sample the grid segment at half-node intervals. Cells with holes or
    # edges longer than 1.7 grid steps are excluded by the upstream sampler.
    inside = (end >= 0).all(1) & (end < np.array(grid.ok.shape) - 1).all(1)
    xyz = geometry.sample(grid, end)
    landed = np.isfinite(xyz).all(1)
    intact = landed.copy()
    steps = np.ceil(2 * error[indices] / pitch).astype(int)
    for j in range(1, steps[landed].max(initial=0)):
        active = intact & (steps > j)
        if not active.any():
            break
        rc = start[active] + (end[active] - start[active]) * (j / steps[active, None])
        intact[active] = np.isfinite(geometry.sample(grid, rc)).all(1)
    displacement = np.linalg.norm(xyz - geometry.sample(grid, start), axis=1)
    return {
        "over3": len(indices),
        "outside": int((~inside).sum()),
        "missing_cell": int((inside & ~landed).sum()),
        "broken_path": int((landed & ~intact).sum()),
        "intact_path": int(intact.sum()),
        "close_in_xyz": int((displacement <= 2 * grid.step).sum()),
        "sparse_shoulder": int(sparse.sum()),
    }


def worst():
    src = Path(__file__).with_name("results") / "join-intervals.csv"
    with src.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["eligible"] == "1" and r["development"] == r["upstream_dev"] == "0"
        ]
    return sorted(rows, key=lambda r: -int(r["local_over3"]))[:10]


def audit(code, archives, checkout, matches):
    from windingjoin import geometry

    todo = {r["pair"].split("-")[0]: r for r in worst() if r["scroll"] == code}
    layout = json.loads((checkout / "results" / code / "layout.json").read_bytes())
    with np.load(matches / f"{code}.npz") as z:
        pitch = float(z["mm"])
        for name, items in stream(archives, code):
            if name not in todo:
                continue
            row = todo.pop(name)
            grid = decode(geometry, name, items, layout)
            a = z[row["pair"]]
            if pitch != grid.mm:
                raise ValueError("Wrong grid spacing")
            before, _ = geometry.revised(a, pitch, geometry.blocked(a, pitch), "near")
            stats = paths(grid, a, pitch, np.isfinite(before), geometry)
            if stats["over3"] != int(row["local_over3"]):
                raise ValueError("Different tail count")
            yield {"scroll": code, "pair": row["pair"], **stats}
            if not todo:
                break
    if todo:
        raise ValueError("Missing target grids")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("archives", "checkout", "matches", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    rows = [
        r
        for code in ("0211", "1447", "0139")
        for r in audit(code, args.archives, args.checkout, args.matches)
    ]
    table(args.out, sorted(rows, key=lambda r: -r["over3"]))
