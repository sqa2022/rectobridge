"""Evaluate whole-winding fits and the value of a fixed number of simulated edits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from front import angles
from head_to_head import write_table
from layers import download
from native_grid import (
    STEP,
    WEIGHTS,
    apply,
    estimate,
    features,
    fit,
    load,
    review_order,
)
from repair import read_mesh, write_mesh
from ripple import Surface
from train_grid import prepare
from turn_test import cm2, reference
from winding import SCALE, align, initialize

TURNS = (56, 57, 58, 59, *range(23, 41))


def predicted(net, controls, lines):
    grid, valid, pins = initialize(controls, STEP)
    x, _ = features(grid, valid, pins, lines)
    z, w = estimate(net, x)
    return z, w, fit(valid, pins, z, w)


def stats(q, g, n, mask):
    error = q[mask] - g[mask]
    distance = np.linalg.norm(error, axis=-1)
    depth = np.abs((n[mask] * error).sum(-1))
    return {
        "hidden": len(depth),
        "mean": float(distance.mean()),
        "normal": float(depth.mean()),
        "within2": int((depth <= 2).sum()),
        "over6": int((depth > 6).sum()),
        "p95": float(np.quantile(depth, 0.95)),
    }


def suggestions(valid, pins, w, i):
    # Ask for one additional height per 256 chart vertices.
    budget = int(pins.sum() // 4)
    keys = list(review_order(valid, pins, w, budget))
    if len(keys) != budget:
        raise ValueError("Too few separated candidate edits")
    rng = np.random.default_rng(3753 + i)
    random = list(review_order(valid, pins, rng.random(w.shape), budget))
    if len(random) != budget:
        raise ValueError("Missing control edits")
    return {"priority": keys, "random": random}


def simulate(base, valid, pins, normals, z, w, corrections, truth):
    # Snap the reference displacement to the nearest whole voxel along the draft normal.
    edits = {}
    for i, j in corrections:
        if truth[i, j, 2] > 0:
            delta = truth[i, j] - base[i, j]
            edits[i, j] = round(float(np.dot(delta, normals[i, j])))
    h = fit(valid, pins, z, w, edits)
    return apply(base, valid, normals, h), len(edits)


def study(i, full, controls, z, w, height, phase=None, export=None):
    base, valid, pins = initialize(controls, STEP)
    normals = angles(base, valid).reshape(base.shape)
    proposal = apply(base, valid, normals, height)
    np.testing.assert_array_equal(base[pins], proposal[pins])
    if export:
        folder = export / f"w{i:03}"
        write_mesh(folder / "controls.tifxyz", controls, scale=SCALE / STEP)
        write_mesh(folder / "fit.tifxyz", proposal, scale=SCALE)
    fields = {"cubic": base, "learned": proposal}
    if phase is not None:
        np.testing.assert_array_equal(phase[pins], base[pins])
        fields["phase"] = phase
    choices = suggestions(valid, pins, w, i)
    cropped = np.s_[: len(base), : base.shape[1]]
    truth = full[cropped]
    np.testing.assert_array_equal(truth[pins], base[pins])
    visible = full[..., 2] > 0
    scored = valid & visible[cropped]
    test = scored & ~pins
    ref_normal = angles(full, visible).reshape(full.shape)[cropped]
    common = {
        "turn": i,
        "split": "development" if i == 56 else "test",
        "pins": int(pins.sum()),
        "cm2": cm2(truth, scored),
        "reference_cm2": cm2(full, visible),
        "unverified": int((valid & ~scored).sum()),
    }
    for label, q in fields.items():
        yield dict(**common, method=label, edits=0, **stats(q, truth, ref_normal, test))
    # All edit comparisons omit both sets of queried locations.
    eligible = test.copy()
    for sites in choices.values():
        y, x = zip(*sites)
        eligible[y, x] = False
    yield dict(
        **common,
        method="before",
        edits=0,
        **stats(proposal, truth, ref_normal, eligible),
    )
    for label, sites in choices.items():
        updated, count = simulate(base, valid, pins, normals, z, w, sites, truth)
        np.testing.assert_array_equal(updated[pins], base[pins])
        yield dict(
            **common,
            method=label,
            edits=count,
            **stats(updated, truth, ref_normal, eligible),
        )


def report(rows):
    for split in ("test", "development"):
        for label in ("cubic", "learned", "phase", "before", "random", "priority"):
            group = [r for r in rows if r["split"] == split and r["method"] == label]
            if not group:
                continue
            total = sum(r["hidden"] for r in group)
            hits = 100 * sum(r["within2"] for r in group) / total
            large = 100 * sum(r["over6"] for r in group) / total
            avg = sum(r["mean"] * r["hidden"] for r in group) / total
            print(
                split,
                label,
                len(group),
                total,
                "mean",
                round(avg, 3),
                "within2",
                round(hits, 2),
                "over6",
                round(large, 2),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument(
        "--phase",
        type=Path,
        help="Run the phase baseline, reusing any existing turn_test.py fits",
    )
    p.add_argument("--export", type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    args = p.parse_args()
    torch.set_num_threads(2)
    net = load(args.weights)
    rows = []
    volume = Surface(args.cache)
    for i in TURNS:
        path = prepare(args.work, args.refs, volume, i)
        with np.load(path) as probes:
            controls = probes["pins"]
            z, w, height = predicted(net, controls, probes["lines"])
        phase = None
        if args.phase:
            path = args.phase / f"0139_w{i:03}" / "fit.tifxyz"
            if path.exists():
                phase, _ = read_mesh(path, native=False)
            else:
                phase = align(volume, *initialize(controls, STEP))
                write_mesh(path.parent / "pins.tifxyz", controls, scale=SCALE / STEP)
                write_mesh(path, phase, scale=SCALE)
        g = reference(args.refs, download(args.refs, i).name)
        rows.extend(study(i, g, controls, z, w, height, phase, args.export))
        print(i, flush=True)
    report(rows)
    write_table(args.table, rows)


if __name__ == "__main__":
    main()
