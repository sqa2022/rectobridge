"""Compare matched rays with Scroll Between on PHerc0139."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from head_to_head import write_table
from infill import WEIGHTS, inputs, load, predict

DEVELOPMENT = ((43, 45), (47, 49), (36, 39), (47, 50), (50, 53))
EXTENSION = ((25, 29), (38, 41), (52, 55), (47, 51), (48, 52))
OPEN = (46, 47)


def pairs(start):
    """Two 13-winding blocks, separated by eleven intervening winding numbers."""
    return [(i, i + d) for d in range(1, 5) for i in range(start, start + 13 - d)]


def cases():
    yield "candidate", OPEN
    for key, items in [("development", DEVELOPMENT), ("extension", EXTENSION)]:
        for pair in items:
            yield key, pair
    for pair in pairs(23) + pairs(47):
        if pair not in DEVELOPMENT + EXTENSION and pair != (26, 27):
            yield "additional" if pair[1] - pair[0] > 1 else "adjacent", pair


def file(work, a, b):
    return work / f"PHerc0139-{a}-{b}.npz"


def fold(a, b):
    if b < 47:
        return 47
    if a > 35:
        return 23
    raise ValueError("Neither model excludes this full interval")


def summarize(y, z, conf):
    ok = np.isfinite(y)
    d = np.abs(y[ok] - z[ok])
    keep = conf[ok] >= 0.6
    return {
        "n": len(d),
        "mae": float(d.mean()),
        "median": float(np.median(d)),
        "p90": float(np.quantile(d, 0.9)),
        "within2": int((d <= 2).sum()),
        "over8": int((d > 8).sum()),
        "screened": int(keep.sum()),
        "screened_over8": int((d[keep] > 8).sum()),
        "screened_within2": int((d[keep] <= 2).sum()),
    }


def evaluate(work, group, pair, nets):
    import between

    a, b = pair
    model = fold(a, b)
    with np.load(file(work, a, b)) as data:
        w = data["width"]
        mask = data["mask"]
        profile = np.unpackbits(data["data"], axis=1)
        k = None if pair == OPEN else b - a - 1
        x = inputs(mask, w, profile)
        vote, z, confidence = predict(nets[model], x, w, k)
        common = {"group": group, "lower": a, "upper": b, "trained_from": model}
        outcome = {
            **common,
            "rays": len(w),
            "interior": k,
            "guess": int(vote.argmax()),
            **{f"p{i}": float(v) for i, v in enumerate(vote)},
        }
        if not k:
            return outcome, []
        # Scroll Between reads only width and mask from the ray object in solve().
        rays = SimpleNamespace(width=w, mask=mask)
        other = between.solve(rays, profile, k)
        truth = data["truth"]
        rows = []
        for j in range(k):
            for method, depth in (
                ("even", other.even),
                ("nearest", other.nearest),
                ("estimate", other.estimate),
                ("infill", z),
            ):
                row = summarize(truth[:, j], depth[:, j], confidence[:, j])
                rows.append(
                    {
                        **common,
                        "slot": j + 1,
                        "reference": a + j + 1,
                        "method": method,
                        **row,
                    }
                )
    return outcome, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--public-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    nets = {i: load(w) for i, w in WEIGHTS.items()}
    counts = []
    rows = []
    for group, pair in cases():
        if args.public_only and group not in ("development", "extension"):
            continue
        outcome, results = evaluate(args.work, group, pair, nets)
        counts.append(outcome)
        rows.extend(results)
        print(*pair, outcome["guess"], flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write_table(args.out / "infill-count.csv", counts)
    write_table(args.out / "infill.csv", rows)


if __name__ == "__main__":
    main()
