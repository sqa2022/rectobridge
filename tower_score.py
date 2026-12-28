"""Measure single-sheet recovery on either side of a band boundary."""

import argparse
from itertools import chain
from pathlib import Path

import numpy as np

from band_score import public_grids
from bands import BANDS, REGIONS
from cross_band import charts
from mates import table
from prepare import index
from radial import sheets
from ray_check import Rays
from slab import sheets as core_sheets
from slab_score import references

PANELS = tuple(BANDS)[:3]
CUTS = (6912, 8448)


def panel(strips):
    region = dict(REGIONS["PHerc0175A"], zyx=[7, 0, 0], blocks=[6, 13, 13])
    data = references(strips, index(strips), region)
    return sorted(
        [(key, p + [0, 0, 5376], normal) for key, p, normal in data], key=lambda r: r[0]
    )


def surfaces(path):
    for grid, _, p in sheets(path, allow_strips=True):
        yield p.xyz(grid)


class Span:
    """Score the weaker side of a single grid before taking a maximum."""

    def __init__(self, z, cut):
        self.pairs = np.flatnonzero((z.min(1) < cut) & (z.max(1) > cut))
        self.left = z[self.pairs] <= cut - 8
        self.right = z[self.pairs] >= cut + 8
        self.before = self.left.sum(1)
        self.after = self.right.sum(1)
        self.best = np.zeros((2, len(self.pairs)))

    def measure(self, d):
        delta = d[self.pairs]
        for current, limit in zip(self.best, (3, 6), strict=True):
            hit = delta <= limit
            a = (self.left & hit).sum(1) / self.before.clip(1)
            b = (self.right & hit).sum(1) / self.after.clip(1)
            np.maximum(current, np.minimum(a, b), out=current)

    def rows(self, cut):
        for k, i in enumerate(self.pairs):
            yield {
                "cut": cut,
                "strip": int(i),
                "before": int(self.before[k]),
                "after": int(self.after[k]),
                "both3": float(self.best[0, k]),
                "both6": float(self.best[1, k]),
            }


def evaluate(refs, grids):
    rays = Rays(refs, cosine=np.cos(np.deg2rad(15)))
    z = rays.p[:, 2].reshape(-1, rays.stride)
    checks = [Span(z, c) for c in CUTS]
    for xyz in grids:
        d = rays.measure(xyz)
        if d is not None:
            for check in checks:
                check.measure(d.reshape(z.shape))
    scores = []
    for i, row in enumerate(rays.results()):
        row.pop("id")
        scores.append(dict(strip=i, **row))
    spans = [
        r for cut, check in zip(CUTS, checks, strict=True) for r in check.rows(cut)
    ]
    return scores, spans


def benchmark(refs, grids, name, folder):
    scores, spans = evaluate(refs, grids)
    table(folder / (name + "-panel.csv"), scores)
    table(folder / (name + "-spans.csv"), spans)
    used = [r for r in spans if min(r["before"], r["after"]) >= 12]
    print(
        name,
        len(scores),
        [sum(r[k] for r in scores) for k in ("n", "at3", "single3", "at6")],
        len(used),
        [sum(r[k] >= 0.5 for r in used) for k in ("both3", "both6")],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("strips", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--winding-scan", type=Path)
    cli.add_argument("--independent", type=Path)
    cli.add_argument("--tower", type=Path)
    cli.add_argument("--core", type=Path, help="Also score the two Cartesian views")
    cli.add_argument("--tiles", type=Path)
    a = cli.parse_args()
    if not (a.winding_scan or a.independent or a.tower):
        cli.error("Provide at least one reconstruction")
    if (a.core or a.tiles) and not a.tower:
        cli.error("The Cartesian views require --tower")
    a.out.mkdir(parents=True, exist_ok=True)
    refs = panel(a.strips)
    if a.winding_scan:
        grids = (g for tag in PANELS for g in public_grids(a.winding_scan, tag))
        benchmark(refs, grids, "winding", a.out)
    if a.independent:
        grids = (
            g for tag in PANELS for g in surfaces(a.independent / (tag + "-linked.zip"))
        )
        benchmark(refs, grids, "independent", a.out)
    if a.tower:
        grids = surfaces(a.tower)
        if a.core:
            grids = chain(grids, (s.xyz(o) for o, _, s in core_sheets(a.core)))
        if a.tiles:
            grids = chain(grids, charts(a.tiles, "PHerc0175A"))
        name = (
            "full"
            if a.tiles and a.core
            else "tiles"
            if a.tiles
            else "combined"
            if a.core
            else "tower"
        )
        benchmark(refs, grids, name, a.out)
