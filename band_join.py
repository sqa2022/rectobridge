"""Link the tracing sectors without duplicating a patch or inserting radii."""

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bands import BANDS
from mates import table
from radial import area_cm2, save, sheets
from roll import matches, merge, paths, rims


def proposed(items):
    half = items[0][0].angles // 2
    if any(p.column % half + p.radius.shape[1] > half for _, _, p in items):
        raise ValueError("Expected half-turn patches")
    for cut in (0, half):
        yield from matches(*rims(items, cut))


def chain(items, sequences):
    """Use local sector indices for the cut, then restore the angular origin."""
    grid = items[0][0]
    half = grid.angles // 2
    sector = replace(grid, angles=half)
    local = [(sector, info, replace(p, column=p.column % half)) for _, info, p in items]
    used = set()
    for ids in sequences:
        if len(ids) < 2 or len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError("Repeated or unpaired chart")
        if any(
            items[i][2].column // half == items[j][2].column // half
            for i, j in itertools.pairwise(ids)
        ):
            raise ValueError("Expected alternating sectors")
        joined = list(merge(local, ids))
        # Keep every contributing piece. Back off if a cut splits the path.
        if len(joined) != 1 or joined[0][1] != ids:
            continue
        p = joined[0][0]
        origin = items[ids[0]][2].column // half * half
        q = replace(p, column=p.column + origin)
        area = area_cm2(q.xyz(grid), grid.voxel_um)
        if area < sum(items[i][1]["cm2"] for i in ids):
            continue
        used.update(ids)
        yield q, area, ids
    for i, (_, info, p) in enumerate(items):
        if i not in used:
            yield p, info["cm2"], [i]


def audit(items):
    """Hide the connection at seven interior cuts per sector."""
    step = items[0][0].angles // 16
    for i in range(1, 16):
        if i == 8:
            continue
        a, b = rims(items, i * step)
        expected = len({p.key for p in a} & {p.key for p in b})
        calls = list(matches(a, b[::-1]))
        correct = sum(u.key == v.key for u, v, _ in calls)
        yield expected, len(calls), correct


def link(folder, band):
    path = folder / (band + "-fine.zip")
    with ZipFile(path) as z:
        source = json.loads(z.read("index.json"))["source"]
    items = list(sheets(path))
    grid = items[0][0]
    edges = list(proposed(items))
    combos = list(chain(items, list(paths(edges))))
    groups = [ids for _, _, ids in combos]
    if sorted(itertools.chain.from_iterable(groups)) != list(range(len(items))):
        raise ValueError("Invalid component partition")
    source.update(
        groups=groups,
        changes="Radial M7 tracing, two sectors, angular rim matching and cuts at unsupported seams.",
    )
    result = save(
        folder / (band + "-linked.zip"),
        grid,
        ((p, a) for p, a, _ in combos),
        source,
        multi_turn=True,
    )
    possible, calls, good = map(int, np.sum(list(audit(items)), axis=0))
    return {
        "band": band,
        "cx": grid.cx,
        "cy": grid.cy,
        "fragments": len(items),
        "proposed": len(edges),
        "accepted": len(items) - len(groups),
        "sheets": len(groups),
        "cm2": round(result["cm2"], 4),
        "before": round(max(row["cm2"] for _, row, _ in items), 4),
        "after": round(max(a for _, a, _ in combos), 4),
        "longest": max(p.radius.shape[1] for p, _, _ in combos) / grid.angles,
        "control_possible": possible,
        "control_calls": calls,
        "control_correct": good,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--band", nargs="+", choices=BANDS, default=list(BANDS))
    args = parser.parse_args()
    summary = []
    for key in args.band:
        summary.append(link(args.folder, key))
        print(summary[-1], flush=True)
    table(args.report, summary)
