"""Run paired tracing on public requests or eight disjoint PHerc0139 windings."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_phase import paired
from front_control import solver
from head_to_head import write_table
from paired_cases import PITCH, TURNS, cases
from recenter import load as prior
from recenter import recenter, smooth_trace
from recenter_eval import read_table
from repair import read_mesh
from review_score import evaluate, use_scorer
from ripple import Surface, follow
from tracer import mask
from transport import correct, load, widen

METHODS = ("prior", "front_fixed", "fixed", "front", "transport")


def requests(root, public):
    if public:
        for folder in sorted((root / "cases").iterdir()):
            seed, meta = read_mesh(folder / "sheet.tifxyz", native=False)
            k, s = mask(folder / "known.png"), mask(folder / "area.png")
            info = json.loads((folder / "case.json").read_bytes())
            with np.load(folder / "arrays.npz") as data:
                p, n = data["P"], data["N"]
            yield (
                folder.name,
                info["surface"] + "-" + str(info["location"]),
                info["kind"],
                seed,
                k,
                s,
                1 / meta["scale"][0],
                p,
                n,
                info["spacing_vox"],
            )
    else:
        for i in TURNS:
            for key, seed, k, s, p, n in cases(root / "meshes", i):
                yield (
                    key,
                    key.split("-")[0],
                    key.split("-")[-1],
                    seed,
                    k,
                    s,
                    PITCH,
                    p,
                    n,
                    13.0,
                )


def predictions(volume, model, old, control, seed, k, s, pitch, *, public=False):
    if not (seed[~k] == -1).all():
        raise ValueError("Mask the ground truth before tracing")
    draft = follow(volume, seed, k, s, pitch)
    smooth = smooth_trace(volume, draft, k, s, pitch)
    previous = recenter(volume, old, smooth, k, s)
    fixed = correct(volume, model, smooth, k, s)
    extra = widen(volume, fixed, k, s, pitch)
    for q in (previous, fixed, extra):
        np.testing.assert_array_equal(q[k], seed[k])
        if not np.isfinite(q).all() or (q[s, 2] <= 0).any():
            raise ValueError("Incomplete forecast")
    np.testing.assert_array_equal(fixed[..., 2] > 0, k | s)
    np.testing.assert_array_equal(fixed[s], extra[s])
    out = {"prior": previous, "fixed": fixed, "transport": extra}
    if control:
        # Papyrus Front uses the rounded 5.07 for the original benchmark.
        step = 5.07 if public else pitch
        out["front"] = control(seed, k, s, step, True)
        out["front_fixed"] = control(seed, k, s, step, False)
    return out


def measure(request, outputs):
    key, site, kind, seed, k, s, _, p, n, spacing = request
    np.testing.assert_array_equal(seed[k], p[k])
    row = {"case": key, "site": site, "kind": kind, "cells": int(s.sum())}
    for field in METHODS:
        if field not in outputs:
            continue
        q = outputs[field]
        scores, raw = evaluate(q, p, n, k, s, spacing)
        row[field] = scores["score"]
        row[field + "_outside"] = scores["wrong_sheet"]
        row[field + "_coverage"] = scores["coverage"]
        row[field + "_within2"] = int(
            (raw["covered"][s] & (np.abs(raw["error"][s]) <= 2)).sum()
        )
        row[field + "_vertices"] = int((q[..., 2] > 0).sum() - k.sum())
    return row


def report(rows, public):
    count, groups = (80, 12) if public else (144, 8)
    if (
        len(rows) != count
        or len({r["case"] for r in rows}) != count
        or len({r["site"] for r in rows}) != groups
    ):
        raise ValueError("Incomplete or repeated requests")
    methods = [key for key in METHODS if key in rows[0]]
    for kind in ["all"] + sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        print(
            kind, len(sub), "credit, zero credit, coverage, within two, cases over 10%"
        )
        for field in methods:
            share = [
                100 * np.mean([r[field + suffix] for r in sub])
                for suffix in ("", "_outside", "_coverage")
            ]
            inner = (
                100
                * sum(r[field + "_within2"] for r in sub)
                / sum(r["cells"] for r in sub)
            )
            high = sum(r[field + "_outside"] > 0.1 for r in sub)
            print(field, *np.round(share + [inner], 3), high)
    for key in ("fixed", "transport"):
        paired(rows, key, "prior")
        other = "front_fixed" if key == "fixed" else "front"
        if other in methods:
            paired(rows, key, other)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("public", "paired"))
    p.add_argument("table", type=Path)
    p.add_argument("--upstream", type=Path, default=Path("comparison"))
    p.add_argument("--windings", type=Path, default=Path("windings"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument(
        "--front",
        action="store_true",
        help="Also run the separate Papyrus Front installation",
    )
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    public = args.study == "public"
    if args.report_only:
        report(read_table(args.table), public)
        return
    use_scorer(args.upstream, threads=1)
    volume = Surface(args.cache)
    net, old = load(), prior()
    control = solver(volume) if args.front else None
    rows = []
    for request in requests(args.windings, public):
        seed, k, s, pitch = request[3:7]
        out = predictions(volume, net, old, control, seed, k, s, pitch, public=public)
        rows.append(measure(request, out))
        print(request[0], rows[-1]["transport"], flush=True)
    report(rows, public)
    write_table(args.table, rows)


if __name__ == "__main__":
    main()
