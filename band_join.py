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


def sector_width(grid, count):
    if count < 2 or grid.angles % count or grid.angles // count < 4:
        raise ValueError("Expected equal angular sectors of at least four columns")
    return grid.angles // count


def proposed(items, count=2, matcher=matches):
    grid = items[0][0]
    width = sector_width(grid, count)
    if any(
        g != grid or p.column % width + p.radius.shape[1] > width for g, _, p in items
    ):
        raise ValueError("Expected single-sector patches on one grid")
    for cut in range(0, grid.angles, width):
        yield from matcher(*rims(items, cut))


def chain(items, sequences, count=2):
    """Use local sector indices for the cut, then restore the angular origin."""
    grid = items[0][0]
    width = sector_width(grid, count)
    sector = replace(grid, angles=width)
    local = [
        (sector, info, replace(p, column=p.column % width)) for _, info, p in items
    ]
    used = set()
    for ids in sequences:
        if len(ids) < 2 or len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError("Repeated or unpaired chart")
        if any(
            (items[i][2].column // width + 1) % count != items[j][2].column // width
            for i, j in itertools.pairwise(ids)
        ):
            raise ValueError("Expected consecutive sectors")
        joined = list(merge(local, ids))
        # Keep every contributing piece. Back off if a cut splits the path.
        if len(joined) != 1 or joined[0][1] != ids:
            continue
        p = joined[0][0]
        origin = items[ids[0]][2].column // width * width
        q = replace(p, column=p.column + origin)
        area = area_cm2(q.xyz(grid), grid.voxel_um)
        if area < sum(items[i][1]["cm2"] for i in ids):
            continue
        used.update(ids)
        yield q, area, ids
    for i, (_, info, p) in enumerate(items):
        if i not in used:
            yield p, info["cm2"], [i]


def audit(items, count=2, matcher=matches):
    """Hide the connection at seven interior cuts per sector."""
    width = sector_width(items[0][0], count)
    for i in range(1, count * 8):
        if i % 8 == 0:
            continue
        a, b = rims(items, i * width // 8)
        expected = len({p.key for p in a} & {p.key for p in b})
        calls = list(matcher(a, b[::-1]))
        correct = sum(u.key == v.key for u, v, _ in calls)
        yield expected, len(calls), correct


def link_file(path, dest, band=None, *, branch=False):
    with ZipFile(path) as z:
        source = json.loads(z.read("index.json"))["source"]
    items = list(sheets(path))
    grid = items[0][0]
    count = source.get("sectors", 2)
    if band is None:
        band = source["scan"].split()[0] + f"_z{grid.first_z}-{source['z_stop']}"
    if branch:
        from fan_join import assemble, supported

        matcher = supported
    else:
        matcher = matches
    edges = list(proposed(items, count, matcher))
    combos = list(
        assemble(items, edges, count) if branch else chain(items, paths(edges), count)
    )
    groups = [ids for _, _, ids in combos]
    if sorted(itertools.chain.from_iterable(groups)) != list(range(len(items))):
        raise ValueError("Invalid component partition")
    source.update(
        groups=groups,
        branch=branch,
        changes=f"Radial M7 tracing, {count} sectors, angular rim matching and cuts at unsupported seams.",
    )
    result = save(
        dest,
        grid,
        ((p, a) for p, a, _ in combos),
        source,
        multi_turn=True,
    )
    possible, calls, good = map(int, np.sum(list(audit(items, count, matcher)), axis=0))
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


def link(folder, band):
    return link_file(
        folder / (band + "-fine.zip"), folder / (band + "-linked.zip"), band
    )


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
