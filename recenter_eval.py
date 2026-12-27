"""Compare the PHerc0139 tracer with phase alone on public and transfer requests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_phase import paired
from front import angles
from head_to_head import authors, cases, write_table
from layers import download
from recenter import load, refine
from repair import read_mesh
from review_score import evaluate, use_scorer
from ripple import Surface, follow
from tracer import mask
from train_recenter import problem, windows
from turn_test import reference


def predict(volume, model, grid, known, area, pitch, draft=None):
    if draft is None:
        draft = follow(volume, grid, known, area, pitch)
    improved = refine(volume, model, draft, known, area, pitch)
    for q in (draft, improved):
        np.testing.assert_array_equal(q[known], grid[known])
        np.testing.assert_array_equal(q[..., 2] > 0, known | area)
    return draft, improved


def score(row, predictions, truth, normals, known, area, spacing):
    data = {}
    row["cells"] = int(area.sum())
    for name, q in zip(("phase", "refined"), predictions):
        stats, result = evaluate(q, truth, normals, known, area, spacing)
        row[name] = stats["score"]
        row[name + "_outside"] = stats["wrong_sheet"]
        row[name + "_coverage"] = stats["coverage"]
        data[name] = result
    return row, data


def published(path, volume, model, draft=None):
    grid, meta = read_mesh(path / "sheet.tifxyz", native=False)
    k, s = mask(path / "known.png"), mask(path / "area.png")
    pitch = 1 / meta["scale"][0]
    predictions = predict(volume, model, grid, k, s, pitch, draft)
    info = json.loads((path / "case.json").read_bytes())
    row = {
        "case": path.name,
        "site": info["surface"] + "-" + str(info["location"]),
        "kind": info["kind"],
    }
    with np.load(path / "arrays.npz") as data:
        np.testing.assert_array_equal(k, data["K"])
        np.testing.assert_array_equal(s, data["S"])
        return score(row, predictions, data["P"], data["N"], k, s, info["spacing_vox"])


def transfer_cases(refs, index):
    grid = reference(refs, download(refs, index).name)
    labels = ("extend", "between", "fill")
    for j, truth in enumerate(windows(grid, 9100 + index, count=3)):
        k, s = problem(j + 2)
        site = f"0139_w{index:03}"
        row = {"case": f"{site}-{j}", "site": site, "kind": labels[j]}
        yield row, truth, k, s


def transfer(case, volume, model, draft=None):
    row, truth, k, s = case
    grid = np.where(k[..., None], truth, -1)
    predictions = predict(volume, model, grid, k, s, 20.5 / 4, draft)
    n = angles(truth, np.ones_like(s)).reshape(truth.shape)
    return score(row, predictions, truth, n, k, s, 13.0)


def report(rows, public):
    count, sites = (80, 12) if public else (54, 18)
    if (
        len(rows) != count
        or len({r["case"] for r in rows}) != count
        or len({r["site"] for r in rows}) != sites
    ):
        raise ValueError("Incomplete or duplicated study")
    for kind in ["all"] + sorted({r["kind"] for r in rows}):
        group = [r for r in rows if kind == "all" or r["kind"] == kind]
        fields = [
            "phase",
            "refined",
            "phase_outside",
            "refined_outside",
            "refined_coverage",
        ]
        if public:
            fields += ["grow", "stack"]
        mean = np.array([[r[f] for f in fields] for r in group]).mean(0)
        print(kind, len(group), dict(zip(fields, (mean * 100).round(3).tolist())))
    for field in ("phase", "refined"):
        print(
            field,
            "above 10% zero credit",
            sum(r[field + "_outside"] > 0.1 for r in rows),
        )
    for field in ["phase", "grow", "stack"] if public else ["phase"]:
        paired(rows, "refined", field)


def read_table(path):
    with path.open(newline="") as f:
        return [
            {
                k: v if k in ("case", "site", "kind") else float(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("public", "transfer"))
    p.add_argument("table", type=Path)
    p.add_argument("--upstream", type=Path, default=Path("comparison"))
    p.add_argument("--windings", type=Path, default=Path("windings"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    public = args.study == "public"
    if args.report_only:
        report(read_table(args.table), public)
        return
    use_scorer(args.upstream, threads=1)
    model = load()
    volume = Surface(args.cache)
    rows = []
    if public:
        other = authors(args.upstream)
        for path, _ in cases(args.upstream, args.windings):
            row, _ = published(path, volume, model)
            comp = other[path.name]
            row.update(grow=comp["G"], stack=comp["GF4CmedK"])
            rows.append(row)
            print(row["case"], row["refined"], flush=True)
    else:
        for i in range(23, 41):
            for case in transfer_cases(args.windings / "meshes", i):
                row, _ = transfer(case, volume, model)
                rows.append(row)
                print(row["case"], row["refined"], flush=True)
    write_table(args.table, rows)
    report(rows, public)


if __name__ == "__main__":
    main()
