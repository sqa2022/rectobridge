"""Choose a continuation from fibre evidence and the distance to a CT track."""

import argparse
import json
from math import isfinite, log
from pathlib import Path


def rank(strength, distance_um):
    """Return a top index for review and an optional high-evidence match."""
    values = []
    for fibre, distance in zip(strength, distance_um, strict=True):
        if not (isfinite(fibre) and isfinite(distance) and distance >= 0):
            raise ValueError("Expected a finite strength and nonnegative distance")
        # Weak fibre evidence is uninformative. Floor the distance at about
        # two survey voxels so tiny shifts do not decide an entire ranking.
        values.append(max(0, fibre) - 2.5 * log(max(distance, 20) / 180))
    if len(values) < 2:
        return None, None
    i, j = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:2]
    lead = values[i] - values[j]
    if lead <= 1e-9:
        return None, None
    near = distance_um[i] <= 250 and strength[i] >= 3 and lead >= 2
    match = strength[i] >= 4.2 or near
    return i, i if match else None


def choose(candidates):
    strengths = [r["strength"] for r in candidates]
    distances = [r["from_extension_um"] for r in candidates]
    i, j = rank(strengths, distances)
    return {
        "review": candidates[i]["name"] if i is not None else None,
        "match": candidates[j]["name"] if j is not None else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "result", type=Path, help="A FiberJoin result with CT extension distances"
    )
    args = cli.parse_args()
    print(json.dumps(choose(json.loads(args.result.read_bytes())["candidates"])))
