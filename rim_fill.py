"""Extend the open boundaries of Cartesian sheets without reusing occupied sites."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bands import REGIONS, manifest
from cross_band import TILES, name
from slab import pieces, save, sheets
from stagger import grow
from tower_core import crop


def bins(s, shape):
    y, x = np.nonzero(s.depth)
    h = np.rint(s.depth[y, x] / 8).astype(int).clip(0, shape[2 - s.axis] - 1)
    z, c = y + s.row, x + s.column
    return y, x, ((z, c, h) if s.axis == 0 else (z, h, c))


def extend(items, v, pitch, steps):
    """Reserve an 8-voxel lattice for the old surfaces first. Large charts grow first."""
    used = np.zeros(tuple(np.array(v.shape) // 2), bool)
    for s in items:
        used[bins(s, used.shape)[2]] = True
    for s in sorted(items, key=lambda q: -q.area):
        p = grow(s, v, steps)
        y, x, c = bins(p, used.shape)
        p.depth[y[used[c]], x[used[c]]] = 0
        i, j = s.row - p.row, s.column - p.column
        inside = p.depth[i : i + len(s.depth), j : j + s.depth.shape[1]]
        np.copyto(inside, s.depth, where=s.depth > 0)
        patches = pieces(
            np.where(p.depth > 0, p.depth, np.nan), p.row, p.column, p.axis, pitch, 0
        )
        for out in patches:
            i, j = s.row - out.row, s.column - out.column
            h, w = s.depth.shape
            if i < 0 or j < 0 or i + h > len(out.depth) or j + w > out.depth.shape[1]:
                continue
            if np.array_equal(
                out.depth[i : i + h, j : j + w][s.depth > 0], s.depth[s.depth > 0]
            ):
                used[bins(out, used.shape)[2]] = True
                yield out
                break
        else:
            raise ValueError("Lost original geometry")


def run(cache, tiles, dest, steps=3):
    scroll = "PHerc0800"
    side, corners = TILES[scroll]
    parts = manifest(cache, "PHerc0800_z5376-6912")
    region = REGIONS[scroll]
    dest.mkdir(parents=True, exist_ok=False)
    for y, x in corners:
        f = name(scroll, y, x)
        with ZipFile(tiles / f) as z:
            src = json.loads(z.read("index.json"))["source"]
        if src["scan"] != scroll + " " + region["scan"]:
            raise ValueError("Wrong source")
        src.update(rim_steps=steps)
        _, v = crop(parts, y + side // 2, x + side // 2, side // 4)
        items = []
        for origin, _, s in sheets(tiles / f):
            if origin != [5376, y, x]:
                raise ValueError("Wrong origin")
            items.append(s)
        rows = extend(items, v, region["pitch"], steps)
        doc = save(dest / f, [5376, y, x], rows, src)
        del v
        group = doc["sheets"]
        print(
            y,
            x,
            len(items),
            sum(s["cm2"] for s in group),
            sum(s["vertices"] for s in group),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "tiles", "dest"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    run(a.cache, a.tiles, a.dest)
