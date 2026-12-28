"""Check each surviving angular seam at rays held out of both half-turn traces."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bands import BANDS, manifest
from mates import table
from radial import decode, sheets
from repair import write_mesh


def crossings(grid, patch, count=2):
    """Sample rows bounding at least one newly connected complete quad."""
    width = grid.angles // count
    for col in range(width - patch.column % width, patch.radius.shape[1], width):
        raw = patch.radius[:, col - 1 : col + 1]
        present = np.all(raw > 0, axis=1)
        pair = present[:-1] & present[1:]
        rows = np.flatnonzero(np.r_[False, pair] | np.r_[pair, False])
        if not len(rows):
            continue
        radius = raw[rows].mean(axis=1) / 8
        angle = (patch.column + col - 0.5) * 2 * np.pi / grid.angles
        r = radius[:, None] + np.array([-12, 0, 12])
        z = grid.first_z + (patch.row + rows[:, None]) * grid.dz
        xyz = np.stack(
            np.broadcast_arrays(
                grid.cx + r * np.sin(angle), grid.cy + r * np.cos(angle), z
            ),
            -1,
        )
        yield patch.column + col, xyz


def interpolate(parts, xyz):
    """Bilinear XY probes on an observed Z plane, in block-local coordinates."""
    q = xyz.reshape(-1, 3) / 4
    if np.any(q[:, 2] != np.floor(q[:, 2])):
        raise ValueError("Expected integer mask planes")
    flat = np.zeros(len(q))
    # Group the corners by brick so even a seam through a tile boundary uses
    # both neighbours. Missing Zarr bricks have the documented zero fill.
    base = np.floor(q).astype(int)
    fx, fy = (q - base)[:, :2].T
    coords = []
    weights = []
    for dx, wx in [(0, 1 - fx), (1, fx)]:
        for dy, wy in [(0, 1 - fy), (1, fy)]:
            coords.append((base + [dx, dy, 0])[:, ::-1])
            weights.append(wx * wy)
    cells = np.concatenate(coords)
    keys, offsets = np.divmod(cells, 192)
    labels, inv = np.unique(keys, axis=0, return_inverse=True)
    ids = np.argsort(inv, kind="stable")
    groups = np.split(ids, np.cumsum(np.bincount(inv))[:-1])
    weights = np.concatenate(weights)
    for key, ix in zip(labels, groups, strict=True):
        path = parts.get(tuple(key))
        if path is not None:
            vals = decode(path)[tuple(offsets[ix].T)]
            np.add.at(flat, ix % len(flat), vals * weights[ix])
    return flat.reshape(xyz.shape[:-1])


def inspect(folder, cache, band):
    z = BANDS[band][1]
    parts = {
        (z + i, y, x): path
        for i, group in enumerate(manifest(cache, band))
        for path, y, x in group
    }
    entries = []
    for grid, item, p in sheets(folder / (band + "-linked.zip"), allow_strips=True):
        for cut, q in crossings(grid, p):
            entries.append((item["name"], cut, q))
    if not entries:
        return
    probes = interpolate(parts, np.concatenate([q for _, _, q in entries])) >= 127.5
    lo = 0
    for name, cut, q in entries:
        a, b, c = probes[lo : lo + len(q)].T
        yield {
            "band": band,
            "sheet": name,
            "cut": cut,
            "rows": len(q),
            "center": int(b.sum()),
            "inner": int(a.sum()),
            "outer": int(c.sum()),
        }
        lo += len(q)


def export(folder, band, group, limit, dest):
    """Export the largest joined patches with clear midpoint support."""
    path = folder / (band + "-linked.zip")
    with ZipFile(path) as pack:
        data = json.loads(pack.read("index.json"))
    info = data["source"]
    ids = info.pop("groups")
    seams = {}
    for row in group:
        seams.setdefault(row["sheet"], []).append(row)
    keep = []
    for i, item in enumerate(data["sheets"]):
        cuts = seams.get(item["name"], [])
        if (
            cuts
            and len(cuts) == len(ids[i]) - 1
            and all(row["center"] > max(row["inner"], row["outer"]) for row in cuts)
        ):
            keep.append(i)
    order = sorted(keep, key=lambda i: -data["sheets"][i]["cm2"])[:limit]
    ranks = {i: rank for rank, i in enumerate(order, 1)}
    for i, (g, item, patch) in enumerate(sheets(path, allow_strips=True)):
        if i not in ranks:
            continue
        target = dest / f"{band}-{ranks[i]:03d}.tifxyz"
        write_mesh(target, patch.xyz(g), scale=1 / g.dz)
        meta = dict(info, sheet=item, inputs=ids[i], probes=seams[item["name"]])
        (target / "source.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "cache", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--limit", type=int, default=1)
    cli.add_argument("--band", nargs="+", choices=BANDS, default=list(BANDS))
    a = cli.parse_args()
    if a.limit < 1:
        cli.error("Use a positive limit")
    data = []
    for key in a.band:
        group = list(inspect(a.folder, a.cache, key))
        if a.export:
            export(a.folder, key, group, a.limit, a.export)
        print(
            key,
            len(group),
            sum(row["center"] for row in group),
            sum(row["rows"] for row in group),
            flush=True,
        )
        data.extend(group)
    table(a.out, data)
