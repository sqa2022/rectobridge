"""Hide complete interior tiles before looking for contacts in shifted views."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt

from cavity import restore
from mates import table
from ray_check import LINKS
from slab import sheets
from stagger import combine, load_phase, project, propose
from survey import ROOT


def hide(sheet):
    """Cut a ten-by-ten hole with at least one complete grid line around it."""
    live = np.pad(sheet.depth > 0, 1)
    margin = distance_transform_cdt(live)[1:-1, 1:-1]
    y, x = np.unravel_index(margin.argmax(), margin.shape)
    if margin[y, x] < 7:
        return None
    y, x = int(y) - 5, int(x) - 5
    cut = sheet.depth.copy()
    target = cut[y : y + 10, x : x + 10].copy()
    cut[y : y + 10, x : x + 10] = 0
    return replace(sheet, depth=cut, area=0.0), (
        sheet.row + y,
        sheet.column + x,
        target,
    )


def evaluate(region, folder, limit, skip=0):
    if skip < 0 or limit < 1:
        raise ValueError("Select a nonempty range of charts")
    name = region["scroll"]
    anchors, holes = [], []
    for rank, (_, _, chart) in enumerate(
        sheets(folder / f"{name}-0.zip", skip + limit)
    ):
        if rank < skip:
            continue
        pair = hide(chart)
        if pair:
            cut, target = pair
            anchors.append(cut)
            holes.append(target)
    donors = [[] for _ in anchors]
    for phase in (4, "xy"):
        view = [project(s, phase, 0) for s in load_phase(region, folder, phase)]
        votes = sorted(
            propose(anchors, view, np.array(region["blocks"]) * 192), reverse=True
        )
        taken = np.zeros(len(anchors), int)
        for _, i, j in votes:
            if taken[i] < 4:
                donors[i].append(view[j - len(anchors)])
                taken[i] += 1
        del view

    recovered = close = large = entire = 0
    extra = {
        method + "_" + metric: 0
        for method in ("boundary", "guided")
        for metric in ("within4", "beyond12", "complete")
    }
    for s, neighbors, (y, x, expected) in zip(anchors, donors, holes, strict=True):
        joined = combine(s, neighbors, region["pitch"])
        i, j = y - s.row, x - s.column
        original = s.depth[i - 1 : i + 11, j - 1 : j + 11]
        missing = np.zeros_like(original, dtype=bool)
        missing[1:-1, 1:-1] = True
        y, x = y - joined.row, x - joined.column
        depth = joined.depth[y : y + 10, x : x + 10]
        candidates = restore(original, np.pad(depth, 1), missing)
        for method, z in zip(("boundary", "guided"), candidates, strict=True):
            err = abs(z - expected.ravel())
            extra[method + "_within4"] += int((err <= 4).sum())
            extra[method + "_beyond12"] += int((err > 12).sum())
            extra[method + "_complete"] += int((err <= 4).all())
        error = abs(depth - expected)
        ok = (depth > 0) & (error <= 4)
        recovered += int((depth > 0).sum())
        close += int(ok.sum())
        large += int(((depth > 0) & (error > 12)).sum())
        entire += int(ok.all())
    return {
        "scroll": name,
        "skip": skip,
        "selected": limit,
        "holes": len(holes),
        "points": len(holes) * 100,
        "filled": recovered,
        "within4": close,
        "beyond12": large,
        "complete": entire,
        **extra,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phases", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--limit", type=int, default=40)
    cli.add_argument("--skip", type=int, default=0)
    cli.add_argument("--scroll", nargs="+", choices=sorted(LINKS), default=list(LINKS))
    args = cli.parse_args()
    rows = []
    for r in json.loads((ROOT / "survey-boxes.json").read_bytes()):
        if r["scroll"] in args.scroll:
            rows.append(evaluate(r, args.phases, args.limit, args.skip))
            print(rows[-1], flush=True)
    table(args.out, rows)
