"""Choose a continuation from fibre evidence and the distance to a CT track."""

import argparse
import json
from math import isfinite, log
from pathlib import Path
from statistics import median


def rank(strength, distance_um, *, adaptive=False):
    """Return a top index for review and an optional high-evidence match."""
    distances = []
    for fibre, distance in zip(strength, distance_um, strict=True):
        if not (isfinite(fibre) and isfinite(distance) and distance >= 0):
            raise ValueError("Expected a finite strength and nonnegative distance")
        # Weak fibre evidence is uninformative. Floor the distance at about
        # two survey voxels so tiny shifts do not decide an entire ranking.
        distances.append(max(distance, 20))
    if len(distances) < 2:
        return None, None

    def top(weight):
        values = [
            max(0, fibre) - weight * log(distance / 180)
            for fibre, distance in zip(strength, distances, strict=True)
        ]
        i, j = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:2]
        lead = values[i] - values[j]
        return (i if lead > 1e-9 else None), lead

    first, gap = top(2.5)
    match = None
    if first is not None:
        near = distance_um[first] <= 250 and strength[first] >= 3 and gap >= 2
        if strength[first] >= 4.2 or near:
            match = first
    if not adaptive:
        return first, match

    # Give geometry more weight when the nearest continuation stands out
    # from the typical candidate. A changed first choice goes to review.
    pick, _ = top(max(2.5, median(distances) / min(distances)))
    if match is not None and (match != pick or strength[match] < 4):
        match = None
    return pick, match


def choose(candidates, *, adaptive=False):
    strengths = [r["strength"] for r in candidates]
    distances = [r["from_extension_um"] for r in candidates]
    i, j = rank(strengths, distances, adaptive=adaptive)
    return {
        "review": candidates[i]["name"] if i is not None else None,
        "match": candidates[j]["name"] if j is not None else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "result", type=Path, help="A FiberJoin result with CT extension distances"
    )
    cli.add_argument("--adaptive", action="store_true")
    args = cli.parse_args()
    candidates = json.loads(args.result.read_bytes())["candidates"]
    print(json.dumps(choose(candidates, adaptive=args.adaptive)))
