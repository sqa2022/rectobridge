"""Compare the best intact grid in each collection without mixing point hits."""

import argparse
import csv
from pathlib import Path

from mates import table
from ray_check import LINKS
from ray_summary import METRICS, load
from survey import ROOT


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def combine(earlier, center, shifted):
    groups = [load(p) for p in (earlier, center, shifted)]
    if not all(g.keys() == groups[0].keys() for g in groups):
        raise ValueError("Different strips")
    standards = {(r["scroll"], r["method"]): r for r in rows(ROOT / "normal-rays.csv")}
    for key in LINKS:
        screens = []
        ids = sorted(uid for uid in groups[0] if uid.split("-")[0] == key)
        target = standards[key, "first-pass"]
        prior = standards[key, "three"]
        if len(ids) != int(target["strips"]):
            raise ValueError("Expected the same fixed panels")
        totals = {
            "scroll": key,
            "strips": len(ids),
            "n": int(target["n"]),
            "first3": int(target["at3"]),
            "first_single": int(target["single3"]),
            "earlier": int(prior["single3"]),
        }
        items = []
        for rank, uid in enumerate(ids):
            a, b, c = [g[uid] for g in groups]
            if not all(int(t["n"]) == 336 for t in (a, b, c)):
                raise ValueError("Unexpected reference size")
            x, y, z = [int(t["single3"]) for t in (a, b, c)]
            items.append(
                {
                    "scroll": key,
                    "strip": rank,
                    "earlier": x,
                    "main": y,
                    "alternate": z,
                    "paired": max(y, z),
                    "combined": max(x, y),
                    "combined_alternate": max(x, z),
                }
            )
        if sum(t["earlier"] for t in items) != totals["earlier"]:
            raise ValueError("Earlier reconstruction does not reproduce")
        for prefix, g, folder in (
            ("main", groups[1], center),
            ("alternate", groups[2], shifted),
        ):
            for m in METRICS:
                totals[f"{prefix}_{m}"] = sum(int(g[i][m]) for i in ids)
            checks = rows(folder / (key + "-stats.csv"))
            if len(checks) != 2 or {q["axis"] for q in checks} != {"0", "1"}:
                raise ValueError("Expected two orthogonal passes")
            screens.extend(dict(scroll=key, run=prefix, **q) for q in checks)
        for column in ("paired", "combined", "combined_alternate"):
            totals[column] = sum(t[column] for t in items)
        yield totals, items, screens


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "center", "shifted", "dest"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    runs = list(combine(a.earlier, a.center, a.shifted))
    table(a.dest / "march.csv", [summary for summary, _, _ in runs])
    table(a.dest / "march-strips.csv", [row for _, items, _ in runs for row in items])
    table(a.dest / "march-probes.csv", [s for _, _, screens in runs for s in screens])
