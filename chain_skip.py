"""Challenge the geometry with one or two absent turns, before checking their names."""

import argparse
from pathlib import Path

import numpy as np
from windingjoin.geometry import grid

from chain_run import CENTER, SCAN, TURNS
from mates import table
from turn_chain import guard, link, order, patch, spacing


def challenge(grids):
    seq, _, radius = order(grids, CENTER)
    ordered = [grids[i] for i in seq]
    if tuple(g.name for g in ordered) != TURNS:
        raise ValueError("Geometric order differs from the registration list")
    for skipped in (0, 1, 2):
        for i in range(len(grids) - 1 - skipped):
            j = i + skipped + 1
            a, b = ordered[i], ordered[j]
            gap = radius[i] - radius[j]
            vote = (gap[np.isfinite(gap)] > 0).mean()
            ratio = spacing(radius, i, j)
            passed = accepted = False
            try:
                link(a, b)
                passed = True
                guard(vote, ratio)
                accepted = True
            except patch.JoinRejected:
                pass
            yield {
                "removed": skipped,
                "left": a.name,
                "right": b.name,
                "spacing_ratio": None if ratio is None else round(ratio, 6),
                "local": int(passed),
                "checked": int(accepted),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    names = np.random.default_rng(2026).permutation(TURNS[::-1])
    grids = [grid(args.meshes / name, SCAN.voxel_um, columns=1) for name in names]
    table(args.out, list(challenge(grids)))
