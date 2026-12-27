"""Offline audit of the frozen predictions and published branch calls."""

import numpy as np

from fork_bench import RESULTS, SERIES, read_rows


def key(r):
    return r["scroll"], r["place"]


def ranked(name):
    truth = {
        key(r): r for r in read_rows(RESULTS / "fork_keys.csv") if r["series"] == name
    }
    rows = []
    for p in read_rows(RESULTS / f"fork_{name}.csv"):
        info = truth.pop(key(p))
        rows.append(
            dict(
                info,
                confidence=float(p["confidence"]),
                choice="A" if float(p["score"]) > 0 else "B",
            )
        )
    if truth:
        raise ValueError("Missing case")
    return sorted(rows, key=lambda r: -r["confidence"])


def count(rows, field="choice"):
    return sum(r[field] == r["key"] for r in rows)


def summary(rows):
    return f"{count(rows)}/{len(rows)}"


def paired(rows, m, field, seed=2841):
    """Bootstrap the difference of two correct counts at fixed selections."""
    groups = sorted({r["group"] for r in rows})
    matrix = np.zeros((len(groups), 4), int)
    for i, r in enumerate(rows):
        g = groups.index(r["group"])
        if i < m:
            matrix[g, :2] += [r["choice"] == r["key"], 1]
        if r[field] in ("A", "B"):
            matrix[g, 2:] += [r[field] == r["key"], 1]
    if matrix[:, 3].sum() != m:
        raise ValueError("Review budgets must match")
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(groups), size=(10000, len(groups)))
    a, b, c, d = matrix[idx].sum(axis=1).T
    ok = (b > 0) & (d > 0)
    low, high = np.percentile(100 * (a[ok] / b[ok] - c[ok] / d[ok]), [2.5, 97.5])
    return round(float(low), 2), round(float(high), 2)


def describe(name):
    rows = ranked(name)
    print(name, summary(rows), len({r["group"] for r in rows}), "fibre groups")
    for attr in ["scroll", "start", "key"]:
        for val in sorted({r[attr] for r in rows}):
            print(" ", val, summary([r for r in rows if r[attr] == val]))
    for field in ["one", "ridge"]:
        answered = [r for r in rows if r[field] in ("A", "B")]
        if not answered:
            continue
        n = len(answered)
        print(
            field,
            n,
            "reference",
            count(answered, field),
            "ours",
            count(rows[:n]),
            "on their calls",
            count(answered),
            "on both",
            summary([r for r in rows[:n] if r[field]]),
            "paired CI (pp)",
            paired(rows, n, field),
        )
    if name == "hundred":
        print("published Ridge budget", summary(rows[:37]))
        seen = {r["group"] for r in ranked("aligned")}
        print("no shared fibre", summary([r for r in rows if r["group"] not in seen]))
    for t in [0.35, 0.25, 0.20, 0.0]:
        selected = [r for r in rows if r["confidence"] >= t]
        print(
            t,
            summary(selected),
            "on OneSheet blanks",
            summary([r for r in selected if not r["one"]]),
        )


if __name__ == "__main__":
    for name in SERIES:
        describe(name)
