"""Score the collection of automatic charts on the same marked strips as TOWER."""

import argparse
import csv
from pathlib import Path

import numpy as np
from incline_blocks import REGIONS
from incline_score import references
from mates import table
from ray_check import Rays
from survey import ROOT


def scores(scroll):
    def rows(file):
        with (ROOT / file).open() as f:
            yield from csv.DictReader(f)

    if scroll == "PHerc0175A":
        for a, b in zip(rows("tower-winding.csv"), rows("tower-full.csv"), strict=True):
            if a["strip"] != b["strip"]:
                raise ValueError("Strip order mismatch")
            yield [int(r[k]) for r in (a, b) for k in ("at3", "single3")]
    else:
        for r in rows("directions-strips.csv"):
            yield [
                int(r[k])
                for k in ("winding", "winding_one", "extended", "extended_one")
            ]


def pick(strips, region):
    scroll, corner, _ = REGIONS[region]
    refs = references(strips, scroll)
    indices = []
    for j, (key, _, _) in enumerate(refs):
        mark = np.load(strips / (key + ".npy"))[24, 56]
        if np.array_equal(mark // 768, corner):
            indices.append(j)
    return indices, [refs[i] for i in indices]


def bench(strips, region, archive):
    scroll = REGIONS[region][0]
    original = list(scores(scroll))
    indices, refs = pick(strips, region)
    rays = Rays(refs, cosine=np.cos(np.deg2rad(15)))
    with np.load(archive, allow_pickle=False) as grids:
        for k in grids.files:
            rays.measure(grids[k])
        total = len(grids.files)
    for j, r in zip(indices, rays.results(), strict=True):
        a, b, c, d = original[j]
        yield {
            "region": region,
            "strip": j,
            "charts": total,
            "n": r["n"],
            "winding": a,
            "winding_one": b,
            "previous": c,
            "previous_one": d,
            "auto": r["at3"],
            "auto_one": r["single3"],
            "auto2": r["at2"],
            "auto6": r["at6"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strips", type=Path)
    parser.add_argument("region", choices=REGIONS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    result = list(bench(a.strips, a.region, a.archive))
    table(a.out, result)
    print(
        a.region,
        len(result),
        {k: sum(r[k] for r in result) for k in list(result[0])[3:]},
    )
