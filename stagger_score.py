"""Measure winding contacts on the same fixed ATLAS normals before and after joining."""

import argparse
import json
from pathlib import Path

import numpy as np

from mates import table
from prepare import index
from ray_check import LINKS, Rays
from slab_score import references
from stagger import OFFSETS, stitch
from survey import ROOT


def score(region, folder, phases, *, xy=False):
    lo = np.asarray(region["zyx"])[::-1] * 768
    refs = [(key, p + lo, u) for key, p, u in references(folder, index(folder), region)]
    before, after = Rays(refs), Rays(refs)
    rows = []
    for delta, i, anchor, joined in stitch(
        region, phases, tuple(OFFSETS) if xy else (0, 4)
    ):
        origin = lo[::-1] + OFFSETS[delta]
        b = anchor.xyz(origin)
        before.measure(b)
        if anchor is joined:
            after.measure(b)
        else:
            y = anchor.row - joined.row
            x = anchor.column - joined.column
            sub = joined.depth[y : y + len(anchor.depth), x : x + anchor.depth.shape[1]]
            mask = anchor.depth > 0
            if not np.array_equal(anchor.depth[mask], sub[mask]):
                raise ValueError("A measured anchor vertex moved")
            after.measure(joined.xyz(origin))
        rows.append((anchor.area, joined.area))
    if np.any(after.best > before.best + 1e-6) or np.any(after.single < before.single):
        raise ValueError("A previously covered reference point was lost")
    a, b = np.asarray(rows).T
    details = {
        "scroll": region["scroll"],
        "charts": len(rows),
        "extended": int((b > a + 1e-7).sum()),
        "largest_before": float(a.max()),
        "largest_after": float(b.max()),
    }
    lines = []
    for base, new in zip(before.results(), after.results(), strict=True):
        lines.append(
            dict(
                new,
                **{"before_" + k: base[k] for k in ("at2", "at3", "at6", "single3")},
            )
        )
    print(details, flush=True)
    print(
        region["scroll"],
        len(refs),
        *[
            round(sum(r[k] for r in lines) / len(after.p), 5)
            for k in ("before_at3", "at2", "at3", "at6", "before_single3", "single3")
        ],
        flush=True,
    )
    return details, lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("strips", type=Path)
    cli.add_argument("phases", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--xy", action="store_true")
    cli.add_argument("--scroll", nargs="+", choices=sorted(LINKS), default=list(LINKS))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for region in json.loads((ROOT / "survey-boxes.json").read_bytes()):
        name = region["scroll"]
        if name in args.scroll:
            details, lines = score(region, args.strips, args.phases, xy=args.xy)
            table(args.out / f"{name}.csv", lines)
            table(args.out / f"{name}-stats.csv", [details])
