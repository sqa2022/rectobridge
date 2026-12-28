"""Remove one or two successive turns before shuffling and ranking the stack again."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from windingjoin.geometry import grid

from chain_core import core_guard, coverage
from chain_run import CENTER, SCAN, TURNS
from mates import table
from turn_chain import guard, link, order, patch, spacing


def challenge(grids, library):
    @cache
    def contact(i, j):
        try:
            link(grids[i], grids[j])
        except patch.JoinRejected:
            return False
        return True

    @cache
    def interior(i, j):
        return coverage(grids[i], grids[j], library)

    rng = np.random.default_rng(2026)
    n = len(grids)
    for removed in (0, 1, 2):
        for i in range(n - 1 - removed):
            j = i + removed + 1
            # The registration index is used to construct and score the deletion.
            # Nothing about the omitted charts enters the remaining radial bins.
            ids = rng.permutation([*range(i + 1), *range(j, n)])
            seq, votes, radii = order([grids[u] for u in ids], CENTER)
            ranked = ids[seq]
            k = int(np.flatnonzero(ranked == i)[0])
            if k + 1 >= len(seq) or ranked[k + 1] != j:
                raise ValueError("Wrong order after deletion")
            vote = votes[k]
            ratio = spacing(radii, k, k + 1)
            local = contact(i, j)
            passed = False
            accepted = False
            reason = "No local seam"
            one = two = None
            if local:
                try:
                    guard(vote, ratio)
                    passed = True
                    fractions = [interior(i, j), interior(j, i)]
                    one, two = np.round(np.max(fractions, axis=0), 6)
                    core_guard(vote, fractions)
                    accepted = True
                    reason = ""
                except patch.JoinRejected as e:
                    reason = str(e)
            yield {
                "removed": removed,
                "left": grids[i].name,
                "right": grids[j].name,
                "outer_fraction": round(float(vote), 6),
                "local": int(local),
                "spacing": int(passed),
                "one_step": one,
                "two_steps": two,
                "core": int(accepted),
                "reason": reason,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = [grid(args.inputs / name, SCAN.voxel_um, columns=1) for name in TURNS]
    table(args.output, list(challenge(data, args.library)))
