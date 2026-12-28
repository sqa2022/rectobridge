"""Assemble adjacent sectors and audit on hidden internal cuts from the same sweep."""

import argparse
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

from band_join import chain, sector_width
from mates import table
from radial import save, sheets
from roll import Rim, matches, paths, rims


def cuts(items, count):
    """Keep the radii for just one seam in memory; pass only IDs to the path solver."""
    grid = items[0][0]
    width = sector_width(grid, count)
    bins = [[] for _ in range(count)]
    for j, (g, _, p) in enumerate(items):
        if g != grid or p.column % width + p.radius.shape[1] > width:
            raise ValueError("Patch crosses boundary or mismatched grid")
        bins[p.column // width].append(j)
    for i in range(count):
        ids = bins[i - 1] + bins[i]
        if not ids:
            continue
        sample = [items[j] for j in ids]
        left, right = rims(sample, i * width)
        for a, b, w in matches(left, right):
            yield Rim(ids[a.key], None), Rim(ids[b.key], None), w


def audit(items, count):
    """Separate controls. Hide one interior connection per sector, reverse query order."""
    width = sector_width(items[0][0], count)
    for i in range(count):
        local = [item for item in items if item[2].column // width == i]
        if not local:
            continue
        left, right = rims(local, i * width + width // 2)
        possible = len({p.key for p in left} & {p.key for p in right})
        calls = list(matches(left, right[::-1]))
        yield {
            "sector": i,
            "possible": possible,
            "calls": len(calls),
            "matched": sum(a.key == b.key for a, b, _ in calls),
        }


def bounded(items, sequences, count):
    width = sector_width(items[0][0], count)
    height = max(p.row + len(p.radius) for _, _, p in items)
    limit = 12_000_000 // (height * width)
    if limit < 2:
        raise ValueError("Sectors too wide")
    for group in sequences:
        for i in range(0, len(group), limit):
            if len(group) - i >= 2:
                yield group[i : i + limit]


def connect(folder):
    path = folder / "charts.zip"
    with ZipFile(path) as z:
        meta = json.loads(z.read("index.json"))
    source = meta["source"]
    count = source["sectors"]
    items = list(sheets(path))
    grid = items[0][0]
    edges = list(cuts(items, count))
    print("proposed", len(edges), flush=True)
    groups = bounded(items, paths(edges), count)
    pieces = list(chain(items, groups, count))
    pieces.sort(key=lambda row: -row[1])
    ids = [g for _, _, g in pieces]
    if sorted(itertools.chain.from_iterable(ids)) != list(range(len(items))):
        raise ValueError("Invalid chart partition")
    source.update(
        groups=ids,
        changes="Disjoint sector interiors, rim assignment and supported seam cuts",
    )
    result = save(
        folder / "linked.zip",
        grid,
        ((p, a) for p, a, _ in pieces),
        source,
        multi_turn=True,
    )
    print(
        "linked", len(pieces), result["cm2"], max(a for _, a, _ in pieces), flush=True
    )
    controls = list(audit(items, count))
    table(folder / "cuts.csv", controls)
    data = dict(
        scan=source["scan"].split()[0],
        blocks=source["blocks"],
        scale=source["scale"],
        fragments=len(items),
        largest_before=max(r["cm2"] for _, r, _ in items),
        proposed=len(edges),
        links=len(items) - len(ids),
        remaining=len(ids),
        area_before=meta["cm2"],
        area=result["cm2"],
        largest=pieces[0][1],
        longest=max(p.radius.shape[1] for p, _, _ in pieces) / grid.angles,
        **{
            k: sum(row[k] for row in controls) for k in ["possible", "calls", "matched"]
        },
    )
    table(folder / "scan.csv", [data])
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(connect(p.parse_args().folder))
