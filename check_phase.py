"""Recompute the paired comparisons from the released case tables, offline."""

import csv
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent / "results"


def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def paired(rows, method, control):
    site = np.array([r["site"] for r in rows])
    x = np.array([float(r[method]) - float(r[control]) for r in rows])
    labels = np.unique(site)
    sums = np.array([x[site == key].sum() for key in labels])
    count = np.array([(site == key).sum() for key in labels])
    index = np.random.default_rng(251).integers(len(labels), size=(10000, len(labels)))
    sample = sums[index].sum(1) / count[index].sum(1)
    lo, hi = np.percentile(100 * sample, [2.5, 97.5])
    print(
        f"{method} vs {control}: {100 * x.mean():+.3f} points [{lo:+.2f}, {hi:+.2f}], better on {(x > 0).sum()}/{len(rows)}"
    )


def bench(rows):
    assert len({r["case"] for r in rows}) == len(rows) == 80
    assert len({r["site"] for r in rows}) == 12
    assert all(int(r["cells"]) - int(r["held"]) == 12 for r in rows)
    print(sum(int(r["cells"]) for r in rows), "target positions")
    methods = ["ct", "local", "grow", "stack", "phase", "trace", "edited"]
    print(" ".join(methods))
    for label in ["fill", "extend", "context", "all"]:
        subset = [r for r in rows if label == "all" or r["kind"] == label]

        def metric(key, subset=subset):
            return np.array([float(r[key]) for r in subset])

        print(
            label,
            len(subset),
            " ".join(f"{100 * metric(key).mean():.3f}" for key in methods),
        )
        for key in ["ct_outside", "outside", "trace_outside", "edited_outside"]:
            print(
                key,
                f"{100 * metric(key).mean():.3f}% ({(metric(key) > 0.10).sum()} failed)",
                end=" ",
            )
        print()
    for control in ["ct", "local", "grow", "stack"]:
        paired(rows, "phase", control)
    paired(rows, "edited", "trace")
    for r in sorted(rows, key=lambda x: float(x["phase"]))[:3]:
        print(r["case"], r["phase"], r["edited"])


def turns(rows):
    assert len(rows) == 8 and len({r["winding"] for r in rows}) == 4
    for name in ["cubic", "phase"]:
        s = [r for r in rows if r["method"] == name]
        assert len({r["winding"] for r in s}) == 4

        def total(key, s=s):
            return sum(float(r[key]) for r in s)

        print(
            name,
            " ".join(
                f"{k}={total(k):.2f}"
                for k in [
                    "reference",
                    "pins",
                    "hidden",
                    "unknown",
                    "cm2",
                    "reference_cm2",
                ]
            ),
        )
        for field in ["mean", "normal"]:
            print(
                field,
                round(
                    np.average(
                        [float(r[field]) for r in s],
                        weights=[int(r["hidden"]) for r in s],
                    ),
                    4,
                ),
            )
        for field in ["within2", "over6"]:
            print(field, round(100 * total(field) / total("hidden"), 3))


if __name__ == "__main__":
    bench(read(BASE / "benchmark.csv"))
    turns(read(BASE / "turns.csv"))
