"""Summarise matched spiralrepair.score outputs without publishing fibre identifiers."""

import argparse
import json
from pathlib import Path

import numpy as np

from mates import table

COLUMNS = (
    "samples",
    "covered",
    "turn10",
    "turn25",
    "turn50",
    "turn100",
    "um17",
    "um42",
    "um84",
    "um168",
)


def counts(result):
    rows = result["per_fibre"]
    keys = [(a[0], a[1]) for a in rows]
    n = np.asarray([a[1:] for a in rows], dtype=np.int64)
    if len({name for name, _ in keys}) != len(keys):
        raise ValueError("Repeated fibre name")
    if (
        n.shape != (result["fibres"], len(COLUMNS))
        or n[:, 0].sum() != result["samples"]
    ):
        raise ValueError("Invalid sample counts")
    return keys, n


def summary(data, label, exclude=()):
    keys, base = counts(data["VOLUTA"])
    take = np.array([k not in exclude for k, _ in keys], bool)
    if not take.any():
        raise ValueError("No eligible fibres")
    rows = []
    for name, result in data.items():
        other, a = counts(result)
        if other != keys:
            raise ValueError("Expected identical fibre order and lengths")
        row = {"region": label, "model": name, "fibres": int(take.sum())}
        row.update(zip(COLUMNS, a[take].sum(0), strict=True))
        for measure in ("turn25", "um42"):
            j = COLUMNS.index(measure)
            delta = (a - base)[take, j]
            row[measure + "_better"] = int((delta > 0).sum())
            row[measure + "_worse"] = int((delta < 0).sum())
        rows.append(row)
    return rows


def report(first, second, full):
    # A fibre can occur in both windows. Count each only once for the full height.
    selected = set()
    rows = []
    for name, window in [("5320-7980", first), ("8000-11000", second)]:
        rows.extend(summary(window, name))
        selected.update(k for k, _ in counts(window["VOLUTA"])[0])
    rows.extend(summary(full, "0-20000"))
    rows.extend(summary(full, "other-fibres", selected))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "full", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    runs = [
        json.loads(path.read_bytes()) for path in (args.first, args.second, args.full)
    ]
    table(args.output, report(*runs))
