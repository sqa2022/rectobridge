"""Read the same three marks using CT and two winding fields."""

import argparse
from math import copysign, isfinite, tanh
from pathlib import Path

from fork_bench import RESULTS, SERIES, read_rows
from mates import table


def witness(local, first, second):
    """Bound the total contribution of the two correlated geometric readings."""
    if not all(isfinite(v) for v in (local, first, second)):
        raise ValueError("Need two finite distances per reconstruction")
    return local + 0.5 * tanh((first + second) / 36)


def key(row):
    return row["series"], row["place"]


def study(auto, best):
    guesses = []
    first = {key(r): r for r in read_rows(auto)}
    second = {key(r): r for r in read_rows(best)}
    for name in SERIES:
        for r in read_rows(RESULTS / f"fork_{name}.csv"):
            if r["scroll"] != "PHerc0139":
                continue
            local = copysign(float(r["confidence"]), float(r["score"]))
            a, b = first.pop((name, r["place"])), second.pop((name, r["place"]))
            x, y = [float(t["b"]) - float(t["a"]) for t in (a, b)]
            score = witness(local, x, y)
            guesses.append((name, r["place"], int(a["cut"]), local, x, y, score))
    if first or second:
        raise ValueError("Unmatched cases")
    # Join to the answer key only after computing all decisions.
    truth = {
        key(r): r["key"]
        for r in read_rows(RESULTS / "fork_keys.csv")
        if r["scroll"] == "PHerc0139"
    }
    for name in SERIES:
        cut = 0
        counts = [0] * 4
        n = 0
        for series, place, c, *votes in guesses:
            if name != series:
                continue
            n += 1
            cut += c
            right = truth.pop((name, place))
            for i, v in enumerate(votes):
                counts[i] += int((v > 0 and right == "A") or (v < 0 and right == "B"))
        yield {
            "series": name,
            "places": n,
            "cross_cut": cut,
            "ct": counts[0],
            "automatic": counts[1],
            "assisted": counts[2],
            "combined": counts[3],
        }
    if truth:
        raise ValueError("Missing cases")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("automatic", "assisted", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    table(a.out, list(study(a.automatic, a.assisted)))
