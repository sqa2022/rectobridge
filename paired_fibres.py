"""Compare runs of spiralrepair.score with the same complete fibre denominator."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from fibre_report import COLUMNS, counts
from mates import table

FIELDS = ("turn25", "um42", "covered", "turn10", "um17", "turn50", "um84")


def sample_pairs(base, model, *, exclude=()):
    keys, left = counts(base)
    other, right = counts(model)
    if keys != other:
        raise ValueError("Fibre names, lengths or order differ")
    keep = np.array([name not in exclude for name, _ in keys], bool)
    for data in [left, right]:
        if (
            (data < 0).any()
            or (data[:, 0] <= 0).any()
            or (data[:, 1] > data[:, 0]).any()
            or (data[:, 2:] > data[:, 1, None]).any()
        ):
            raise ValueError("Inconsistent fibre sample counts")
    if keep.sum() < 2:
        raise ValueError("Need at least two matched fibres")
    return left[keep], right[keep]


def intervals(weights, delta, repeats=10000):
    """Resample complete paired fibres, preserving each fibre's length."""
    random = np.random.default_rng(1391451)
    samples = np.empty((repeats, delta.shape[1]))
    for offset in range(0, repeats, 100):
        m = min(100, repeats - offset)
        idx = random.integers(len(weights), size=(m, len(weights)))
        samples[offset : offset + m] = (
            delta[idx].sum(1) * 100 / weights[idx].sum(1)[:, None]
        )
    return np.percentile(samples, (2.5, 97.5), axis=0)


def compare(base, model, *, exclude=()):
    left, right = sample_pairs(base, model, exclude=exclude)
    idx = [COLUMNS.index(k) for k in FIELDS]
    weights = left[:, 0]
    a, b = left[:, idx], right[:, idx]
    diff = b - a
    low, high = intervals(weights, diff)
    for j, field in enumerate(FIELDS):
        # The secondary paired t-test gives equal weight to each fibre.
        x, y = a[:, j] / weights, b[:, j] / weights
        if np.ptp(y - x) == 0:
            p = 1.0 if x[0] == y[0] else None
        else:
            p = float(ttest_rel(y, x).pvalue)
        yield {
            "field": field,
            "fibres": len(weights),
            "samples": int(weights.sum()),
            "before": int(a[:, j].sum()),
            "after": int(b[:, j].sum()),
            "delta_pp": round(float(diff[:, j].sum() * 100 / weights.sum()), 5),
            "low_pp": round(float(low[j]), 5),
            "high_pp": round(float(high[j]), 5),
            "better": int((diff[:, j] > 0).sum()),
            "worse": int((diff[:, j] < 0).sum()),
            "equal": int((diff[:, j] == 0).sum()),
            "mean_fibre_pp": round(float((y - x).mean() * 100), 5),
            "paired_p": p,
        }


def read(paths):
    out = {}
    for file in paths:
        data = json.loads(file.read_bytes())
        if out.keys() & data.keys():
            raise ValueError("A model occurs in multiple inputs")
        out.update(data)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--method",
        choices=["rim", "anchored", "contact", "smooth", "fused", "pooled"],
        default="rim",
    )
    parser.add_argument("--exclude", type=Path, nargs="+", default=[])
    a = parser.parse_args()
    data = read(a.inputs)
    exclude = set()
    for file in a.exclude:
        exclude.update(k for k, _ in counts(read([file])["VOLUTA"])[0])
    rows = []
    for name, result in data.items():
        if name == a.method or name in ("rim", "anchored"):
            continue
        for row in compare(result, data[a.method], exclude=exclude):
            rows.append(dict(method=a.method, baseline=name, **row))
    table(a.output, rows)
