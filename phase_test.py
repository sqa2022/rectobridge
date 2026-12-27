"""Evaluate the phase tracer on all 80 published PHerc0139 requests."""

import argparse
import json
from pathlib import Path

import numpy as np

from anchors import suggest
from head_to_head import authors, cases, write_table
from repair import read_mesh, write_mesh
from review_score import evaluate, use_scorer
from ripple import Surface, adjust, follow
from tracer import mask


def infer(path, volume, dest):
    g, meta = read_mesh(path / "sheet.tifxyz", native=False)
    known, area = mask(path / "known.png"), mask(path / "area.png")
    q = follow(volume, g, known, area, 1 / meta["scale"][0])
    write_mesh(dest / "trace.tifxyz", q, meta, scale=meta["scale"][0])


def simulate(path, volume, dest):
    q, meta = read_mesh(dest / "trace.tifxyz", native=False)
    k, s = mask(path / "known.png"), mask(path / "area.png")
    pins = suggest(k, s, 12)
    with np.load(path / "arrays.npz") as d:
        targets = d["P"][pins]
    corrected = adjust(volume, q, k, s, pins, targets)
    np.testing.assert_array_equal(corrected[k], q[k])
    np.testing.assert_array_equal(corrected[pins], targets)
    write_mesh(dest / "edited.tifxyz", corrected, meta, scale=meta["scale"][0])


def compare(path, dest):
    from surfnet.eval.score import summary

    info = json.loads((path / "case.json").read_bytes())
    prev, meta = read_mesh(path / "sheet.tifxyz", native=False)
    with np.load(path / "arrays.npz") as d:
        k, s, truth, normals = d["K"], d["S"], d["P"], d["N"]
    np.testing.assert_array_equal(k, mask(path / "known.png"))
    np.testing.assert_array_equal(s, mask(path / "area.png"))
    pins = suggest(k, s, 12)
    hold = s & ~pins
    spacing = info["spacing_vox"]
    row = {
        "case": path.name,
        "site": info["surface"] + "-" + str(info["location"]),
        "kind": info["kind"],
        "size": info["case"]["size"],
        "cells": int(s.sum()),
        "held": int(hold.sum()),
    }
    for name in ("trace", "edited"):
        g, md = read_mesh(dest / (name + ".tifxyz"), native=False)
        np.testing.assert_array_equal(g[k], prev[k])
        np.testing.assert_array_equal(g[..., 2] > 0, k | s)
        if name == "edited":
            np.testing.assert_array_equal(g[pins], truth[pins])
        if md["scale"] != meta["scale"]:
            raise ValueError("Inconsistent grid spacing")
        full, res = evaluate(g, truth, normals, k, s, spacing)
        if name == "trace":
            row.update(
                phase=full["score"],
                outside=full["wrong_sheet"],
                coverage=full["coverage"],
            )
        sub = summary(res, hold, spacing)
        row[name] = sub["score"]
        row[name + "_outside"] = sub["wrong_sheet"]
        np.savez_compressed(
            dest / (name + ".npz"),
            error=res["error"],
            covered=res["covered"],
            pins=pins,
        )
    return row


def collect(data, work, raw, upstream, report):
    ref = authors(upstream)
    rows = []
    for path, _ in data:
        row = json.loads((work / path.name / "review.json").read_bytes())
        ct = json.loads((raw / path.name / "forward.json").read_bytes())
        comp = ref[path.name]
        row.update(
            ct=ct["score"],
            ct_outside=ct["wrong_sheet"],
            grow=comp["G"],
            stack=comp["GF4CmedK"],
            local=comp["RF"],
        )
        rows.append(row)
    write_table(report, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--windings", type=Path, default=Path("windings"))
    p.add_argument("--raw", type=Path, default=Path("eighty"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument("--table", type=Path, default=Path("benchmark.csv"))
    args = p.parse_args()
    use_scorer(args.upstream)
    data = list(cases(args.upstream, args.windings))
    volume = Surface(args.cache)
    for path, _ in data:
        dest = args.work / path.name
        if not (dest / "trace.tifxyz/meta.json").exists():
            infer(path, volume, dest)
        if not (dest / "edited.tifxyz/meta.json").exists():
            simulate(path, volume, dest)
        if not (dest / "review.json").exists():
            row = compare(path, dest)
            (dest / "review.json").write_text(json.dumps(row))
            print(path.name, row["phase"], row["edited"], flush=True)
        ct = args.raw / path.name
        if not (ct / "forward.json").exists():
            stats = raw_score(path, ct)
            (ct / "forward.json").write_text(json.dumps(stats))
    collect(data, args.work, args.raw, args.upstream, args.table)


def raw_score(path, dest):
    g, _ = read_mesh(dest / "trace.tifxyz", native=False)
    spacing = json.loads((path / "case.json").read_bytes())["spacing_vox"]
    with np.load(path / "arrays.npz") as d:
        stats, _ = evaluate(g, d["P"], d["N"], d["K"], d["S"], spacing)
    return stats


if __name__ == "__main__":
    main()
