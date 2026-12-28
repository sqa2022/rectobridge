"""Inspect withheld face centres at the angular and height boundaries."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from band_join import sector_width
from band_probe import interpolate
from bands import BANDS, manifest
from mates import table
from radial import sheets
from repair import write_mesh


def lines(grid, p, width, heights):
    """One probe per complete face. Both packed mask indices must be odd."""
    r = p.radius
    for col in range(width - p.column % width, r.shape[1], width):
        valid = (r[:, col - 1] > 0) & (r[:, col] > 0)
        rows = np.flatnonzero(valid[:-1] & valid[1:])
        if len(rows):
            yield "angle", p.column + col, rows, col - 1
    for cut in heights:
        row, rest = divmod(cut - grid.first_z, grid.dz)
        if rest:
            raise ValueError("Unaligned cut")
        row -= p.row
        if 0 < row < r.shape[0]:
            valid = (r[row - 1] > 0) & (r[row] > 0)
            cols = np.flatnonzero(valid[:-1] & valid[1:])
            if len(cols):
                yield "z", cut, row - 1, cols


def locations(grid, p, y, x):
    r = p.radius
    mid = (r[y, x].astype(float) + r[y + 1, x] + r[y, x + 1] + r[y + 1, x + 1]) / 32
    t = np.atleast_1d((p.column + x + 0.5) * 2 * np.pi / grid.angles)[:, None]
    z = np.atleast_1d(grid.first_z + (p.row + y + 0.5) * grid.dz)[:, None]
    d = mid[:, None] + np.array([-12, 0, 12])
    return np.stack(
        np.broadcast_arrays(grid.cx + d * np.sin(t), grid.cy + d * np.cos(t), z), -1
    )


def measure(parts, queue):
    hits = interpolate(parts, np.concatenate([q for _, q in queue])) >= 127.5
    i = 0
    for row, q in queue:
        inner, centre, outer = map(int, hits[i : i + len(q)].sum(0))
        yield dict(row, faces=len(q), center=centre, inner=inner, outer=outer)
        i += len(q)


def inspect(path, cache, source):
    bands = source["bands"]
    heights = [BANDS[b][1] * 768 for b in bands[1:]]
    parts = {
        (BANDS[b][1] + i, y, x): file
        for b in bands
        for i, group in enumerate(manifest(cache, b))
        for file, y, x in group
    }
    queue = []
    pending = 0
    for grid, item, p in sheets(path, allow_strips=True):
        width = sector_width(grid, source["sectors"])
        for axis, cut, y, x in lines(grid, p, width, heights):
            q = locations(grid, p, y, x)
            queue.append(({"sheet": item["name"], "axis": axis, "cut": cut}, q))
            pending += len(q)
            if pending >= 45000:
                yield from measure(parts, queue)
                queue.clear()
                pending = 0
    if queue:
        yield from measure(parts, queue)


def shortlist(records, source, rows, limit):
    by_sheet = {}
    for row in rows:
        by_sheet.setdefault(row["sheet"], []).append(row)
    kept = []
    for i, (record, ids) in enumerate(zip(records, source["groups"], strict=True)):
        checks = by_sheet.get(record["name"], [])
        if sum(r["axis"] == "angle" for r in checks) != len(ids) - 1:
            continue
        if sum(r["axis"] == "z" for r in checks) != len(source["bands"]) - 1:
            continue
        if all(r["center"] > max(r["inner"], r["outer"]) for r in checks):
            kept.append(i)
    out = sorted(kept, key=lambda i: -records[i]["cm2"])[:limit]
    return {i: by_sheet[records[i]["name"]] for i in out}


def export(path, dest, source, chosen):
    base = {k: v for k, v in source.items() if k != "groups"}
    for i, (grid, item, p) in enumerate(sheets(path, allow_strips=True)):
        if i not in chosen:
            continue
        target = dest / (item["name"] + ".tifxyz")
        xyz = p.xyz(grid)
        write_mesh(target, xyz, scale=1 / grid.dz)
        for j, key in enumerate("xyz"):
            np.testing.assert_array_equal(
                tifffile.imread(target / (key + ".tif")), xyz[..., j]
            )
        meta = dict(base, sheet=item, inputs=source["groups"][i], probes=chosen[i])
        (target / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(target, item["cm2"], item["vertices"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("linked", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--limit", type=int, default=4)
    a = cli.parse_args()
    if a.limit < 1:
        cli.error("Use a positive export count")
    with ZipFile(a.linked) as z:
        doc = json.loads(z.read("index.json"))
    src = doc["source"]
    rows = list(inspect(a.linked, a.cache, src))
    if not rows:
        raise ValueError("No complete faces cross the cuts")
    table(a.report, rows)
    for axis in ("z", "angle"):
        group = [r for r in rows if r["axis"] == axis]
        print(
            axis,
            len(group),
            sum(r["center"] > max(r["inner"], r["outer"]) for r in group),
            [sum(r[k] for r in group) for k in ("faces", "center", "inner", "outer")],
        )
    if a.export:
        export(a.linked, a.export, src, shortlist(doc["sheets"], src, rows, a.limit))
