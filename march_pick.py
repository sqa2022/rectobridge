"""Choose one chart at a marked centre and score it on the other 336 sites."""

import argparse
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc

from march_focus import focus
from march_local import March, crossing_sites
from mates import table
from prepare import index
from ray_check import LINKS, Rays
from slab_score import references
from survey import ROOT, checksums, volume


def check(kernel, folder, cache, r, *, focused=False, anchor=False, rounded=False):
    lo = 768 * np.asarray(r["zyx"])
    refs = list(references(folder, index(folder), r))
    centers = np.array([np.load(folder / (uid + ".npy"))[24, 56] for uid, _, _ in refs])
    if rounded:
        centers = np.rint(centers)
    mask = volume(r, cache, checksums(ROOT / "survey-blocks.csv"))
    local = centers - lo[::-1]
    if focused or anchor:
        picks = [focus(kernel, mask, point, anchor=anchor) for point in local]
    else:
        picks = crossing_sites(kernel, mask, local)
    for rank, (ref, choices) in enumerate(
        sorted(zip(refs, picks, strict=True), key=lambda it: it[0][0])
    ):
        _, p, u = ref
        rays = Rays([("strip", p + lo[::-1], u)])
        flag = "empty"
        count = 0
        if choices:
            chart, info = choices[0]
            flag = info["status"]
            count = info["starts"]
            rays.measure(chart.xyz(lo))
        result = next(iter(rays.results()))
        yield {
            "scroll": r["scroll"],
            "strip": rank,
            "status": flag,
            "sources": count,
            **{k: result[k] for k in ("n", "at2", "at3", "at6")},
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("strips", "cache", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--focus", action="store_true")
    cli.add_argument("--rounded", action="store_true", help="Use integer XYZ marks")
    cli.add_argument("--anchor", action="store_true", help="Refine around the mark")
    args = cli.parse_args()
    kernel = March(args.library)
    regions = {
        r["scroll"]: r for r in json.loads((ROOT / "survey-boxes.json").read_bytes())
    }
    blosc.set_nthreads(1)
    rows = []
    for name in sorted(
        LINKS,
        key=lambda key: key in {"PHerc0175A", "PHerc0306B", "PHerc0846A", "PHerc0846B"},
    ):
        data = list(
            check(
                kernel,
                args.strips,
                args.cache,
                regions[name],
                focused=args.focus,
                anchor=args.anchor,
                rounded=args.rounded,
            )
        )
        print(
            name,
            len(data),
            sum(r["status"] == "supported" for r in data),
            sum(r["at3"] for r in data),
            flush=True,
        )
        rows.extend(data)
    table(args.out, sorted(rows, key=lambda a: (a["scroll"], a["strip"])))
