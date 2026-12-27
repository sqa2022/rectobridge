"""Replay a sparse trace across the registered PHerc0139 windings, at native pitch."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

from front import angles
from repair import read_mesh, write_mesh
from ripple import Surface
from winding import SCALE, align, initialize

TURNS = ("0139_w056", "0139_w057", "0139_w058", "0139_w059")


def reference(root, name):
    coords = [tifffile.imread(root / name / (c + ".tif")) for c in "xyz"]
    return np.stack(coords, axis=-1).astype("f4")


def extract(root, out, name, step=8):
    raw = reference(root, name)
    pins = raw[::step, ::step].copy()
    pins[pins[..., 2] <= 0] = -1
    write_mesh(out / name / "pins.tifxyz", pins, scale=SCALE / step)


def run(vol, where, step=8):
    # No path to the full mesh is needed below.
    pins, meta = read_mesh(where / "pins.tifxyz", native=False)
    start = time.monotonic()
    base, valid, fixed = initialize(pins, step)
    q = align(vol, base, valid, fixed)
    np.testing.assert_array_equal(q[fixed], base[fixed])
    print(where.name, "seconds", round(time.monotonic() - start, 2), flush=True)
    write_mesh(where / "fit.tifxyz", q, meta, scale=SCALE)


def cm2(g, ok):
    # Sum the areas of both triangles of every fully supported reference quad.
    inside = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    a = g[:-1, :-1][inside].astype("f8")
    d = g[1:, 1:][inside] - a
    u = g[1:, :-1][inside] - a
    v = g[:-1, 1:][inside] - a
    total = sum(np.linalg.norm(np.cross(d, t), axis=-1).sum() for t in [u, v])
    return float(total * 0.5 * (9.362e-4) ** 2)


def compare(root, out, name, step=8):
    full = reference(root, name)
    valid = full[..., 2] > 0
    pins, _ = read_mesh(out / name / "pins.tifxyz", native=False)
    fit, _ = read_mesh(out / name / "fit.tifxyz", native=False)
    start, covered, fixed = initialize(pins, step)
    np.testing.assert_array_equal(fit[..., 2] > 0, covered)
    np.testing.assert_array_equal(fit[fixed], start[fixed])
    corners = np.s_[: len(fit), : fit.shape[1]]
    scored = covered & valid[corners]
    test = scored & ~fixed
    truth = full[corners]
    np.testing.assert_array_equal(start[fixed], truth[fixed])
    normal = angles(full, valid).reshape(full.shape)[corners][test]
    meta = {
        "winding": name,
        "reference": int(valid.sum()),
        "pins": int(fixed.sum()),
        "hidden": int(test.sum()),
        "unknown": int((covered & ~valid[corners]).sum()),
        "cm2": cm2(truth, scored),
        "reference_cm2": cm2(full, valid),
    }
    for method, q in (("cubic", start), ("phase", fit)):
        delta = q[test] - truth[test]
        error = np.linalg.norm(delta, axis=-1)
        depth = np.abs((normal * delta).sum(-1))
        yield dict(
            **meta,
            method=method,
            mean=float(error.mean()),
            normal=float(depth.mean()),
            within2=int((depth <= 2).sum()),
            over6=int((depth > 6).sum()),
            p95=float(np.quantile(depth, 0.95)),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["extract", "fit", "score"])
    p.add_argument("work", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument("--turn", choices=TURNS)
    args = p.parse_args()
    names = [args.turn] if args.turn else TURNS
    if args.action == "extract":
        for name in names:
            extract(args.refs, args.work, name)
    elif args.action == "fit":
        volume = Surface(args.cache)
        for name in names:
            run(volume, args.work / name)
    else:
        rows = [row for name in names for row in compare(args.refs, args.work, name)]
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
