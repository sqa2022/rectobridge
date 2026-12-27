"""Predict and evaluate against RectoLocalScrollSolvers at its recorded locations."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from march import load
from prepare import HOST, Volume
from repair import read_mesh
from tracer import mask, masked

VOLUMES = {"PHerc0139": "20250728140407", "PHerc0211": "20250821151803"}


def source(name, cache):
    key = f"{VOLUMES[name]}-9.362um-1.2m-113keV-masked.zarr"
    return Volume(f"{HOST}{name}/volumes/{key}/0", name, cache)


def cases(root, windings=None):
    if windings is not None:
        names = sorted((windings / "cases").glob("*/case.json"))
        if len(names) != 80:
            raise ValueError("Run windings.py first")
        for f in names:
            yield f.parent, "PHerc0139"
    else:
        for f in sorted((root / "examples").glob("*/case.json")):
            yield f.parent, "PHerc0139"
        directory = root / "benchmark/finetune_pherc0211/cases"
        for f in sorted(directory.glob("*/case.json")):
            yield f.parent, "PHerc0211"


def predict(path, scan, out, weights):
    start = perf_counter()
    destination = out / path.name / "trace.tifxyz"
    masked(
        scan,
        path / "sheet.tifxyz",
        path / "known.png",
        path / "area.png",
        destination,
        weights,
    )
    print(path.name, round(perf_counter() - start, 2), "s", flush=True)


def authors(root):
    results = root / "docs/results"
    other = results / "finetune_pherc0211"
    rows = {}
    for f in [
        results / "scores.jsonl",
        results / "scores_recto.jsonl",
        other / "scores_base.jsonl",
        other / "scores_ft.jsonl",
        other / "scores_recto.jsonl",
    ]:
        for line in f.read_text().splitlines():
            record = json.loads(line)
            name = record["case"]["name"]
            prefix = "ft_" if f.stem == "scores_ft" else ""
            row = rows.setdefault(name, {})
            for m, v in record["methods"].items():
                row[prefix + m] = v["score"]
    return rows


def score(path, out, baselines, chunk=1200):
    from surfnet.eval.score import summary
    from surfnet.eval.score_gpu import score_surface

    saved = out / path.name
    q, meta = read_mesh(saved / "trace.tifxyz", native=False)
    g, orig = read_mesh(path / "sheet.tifxyz", native=False)
    info = json.loads((path / "case.json").read_bytes())
    name = info["name"]
    with np.load(path / "arrays.npz") as z:
        k, s = z["K"], z["S"]
        np.testing.assert_array_equal(mask(path / "known.png"), k)
        np.testing.assert_array_equal(mask(path / "area.png"), s)
        np.testing.assert_array_equal(q[k], g[k])
        np.testing.assert_array_equal(q[..., 2] > 0, k | s)
        assert orig["scale"] == meta["scale"]
        res = score_surface(
            z["P"].astype("f8"),
            z["N"].astype("f8"),
            z["V"],
            s | k,
            s,
            q.astype("f8"),
            q[..., 2] > 0,
            device="cpu",
            chunk=chunk,
        )
    spacing = info["spacing_vox"]
    report = summary(res, s, spacing)
    np.savez_compressed(
        saved / "errors.npz", error=res["error"], covered=res["covered"]
    )
    methods = baselines[name]
    best = max(methods, key=methods.get)
    print(
        name,
        report["score"],
        "vs",
        best,
        methods[best],
        "outside",
        report["wrong_sheet"],
        flush=True,
    )
    return dict(
        case=name,
        kind=info["kind"],
        spacing=spacing,
        **report,
        top=best,
        best=methods[best],
        **methods,
    )


def write_table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("predict", "score"))
    p.add_argument("upstream", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument(
        "--windings",
        type=Path,
        help="Evaluate all 80 PHerc0139 cases instead of the seven examples",
    )
    args = p.parse_args()
    data = list(cases(args.upstream, args.windings))
    if len(data) != (80 if args.windings else 7):
        raise ValueError("Unexpected case count")
    if args.action == "predict":
        weights = load()
        for path, name in data:
            target = args.out / path.name / "trace.tifxyz/meta.json"
            if not target.exists():
                predict(path, source(name, args.cache), args.out, weights)
    else:
        import torch

        torch.set_num_threads(3)
        sys.path.insert(0, str(args.upstream.resolve()))
        ref = authors(args.upstream)
        rows = [score(path, args.out, ref) for path, _ in data]
        write_table(args.out / "scores.csv", rows)


if __name__ == "__main__":
    main()
