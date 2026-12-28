"""Evaluate two co-registered unrollings at each t2 point, without changing either one."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from mates import table
from radial_agreement import voluta
from radial_audit import Distances, points, refs
from surface_fit import normals


def pair(root, fits, t):
    g = voluta(root, t, False)
    delta = np.load(fits / f"t{t:03}.npy")
    if (
        delta.shape != g.shape[:2]
        or not np.isfinite(delta).all()
        or (delta[g[..., 2] <= 0] != 0).any()
        or np.abs(delta).max() > 3
    ):
        raise ValueError("Bad offset map")
    return g, g + delta[..., None] * normals(g)


def evaluate(folder, root, fits, lib, *, meshes=False):
    pts, cuts = points(refs(folder))
    with Distances(lib, pts) as idx:
        first = idx.d2, idx.nearest
        idx.reset()
        second = idx.d2, idx.nearest
        for t in range(1, 119):
            if meshes:
                a, b = voluta(root, t, False), voluta(fits, t, False)
            else:
                a, b = pair(root, fits, t)
            for (idx.d2, idx.nearest), v in ((first, a), (second, b)):
                idx.update(v, t)
            if t % 10 == 0:
                print(t, flush=True)
    old, to = first
    new, tn = second
    for w, (lo, hi) in enumerate(pairwise(cuts), 23):
        row = {"winding": w, "points": hi - lo}
        a, b = old[lo:hi], new[lo:hi]
        for r in (1, 2, 3, 6):
            for key, hits in (
                ("old", a <= r * r),
                ("fit", b <= r * r),
                ("lost", (a <= r * r) & (b > r * r)),
                ("gained", (b <= r * r) & (a > r * r)),
            ):
                row[f"{key}{r}"] = int(hits.sum())
        row["both3_changed"] = int(
            ((a <= 9) & (b <= 9) & (to[lo:hi] != tn[lo:hi])).sum()
        )
        row["both3_jump"] = int(
            ((a <= 9) & (b <= 9) & (abs(to[lo:hi] - tn[lo:hi]) > 1)).sum()
        )
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["refs", "turns", "fits", "library", "output"]:
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--meshes",
        action="store_true",
        help="A second TIFXYZ directory instead of offsets",
    )
    a = p.parse_args()
    table(a.output, list(evaluate(a.refs, a.turns, a.fits, a.library, meshes=a.meshes)))
