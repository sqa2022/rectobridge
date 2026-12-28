"""Cover a stack with four disjoint tiles. Trace each along X and Y."""

import argparse
from itertools import product
from pathlib import Path

from bands import BANDS, REGIONS, manifest
from radial import Kernels
from slab import save, sheets, unwrap
from tower_core import crop

TILES = {
    "PHerc0800": (4608, tuple(product((0, 4608), (768, 5376)))),
    "PHerc0175A": (3072, tuple(product((1536, 4608), (1536, 4608)))),
}


def name(scroll, y, x):
    stop = 6912 if scroll == "PHerc0800" else 9984
    return f"{scroll}_z5376-{stop}_{y}_{x}.zip"


def charts(folder, scroll):
    for y, x in TILES[scroll][1]:
        for origin, key, s in sheets(folder / name(scroll, y, x)):
            if origin != [5376, y, x]:
                raise ValueError("Unexpected tile")
            yield s.xyz(origin)


def build(cache, dest, lib, scroll, minimum=0.05):
    region = REGIONS[scroll]
    bands = [b for b in BANDS if BANDS[b][0] == scroll]
    src = {
        "scan": scroll + " " + region["scan"],
        "level": 2,
        "bands": bands,
        "minimum": minimum,
    }
    parts = [group for band in bands for group in manifest(cache, band)]
    side, corners = TILES[scroll]
    dest.mkdir(parents=True, exist_ok=False)
    for y, x in corners:
        _, v = crop(parts, y + side // 2, x + side // 2, side // 4)
        rows = unwrap(v, region["pitch"], lib, minimum, limit=110)
        doc = save(dest / name(scroll, y, x), [5376, y, x], rows, src)
        del v, rows
        group = doc["sheets"]
        print(
            y,
            x,
            len(group),
            sum(s["cm2"] for s in group),
            max(s["cm2"] for s in group),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--scroll", choices=TILES, required=True)
    cli.add_argument("--minimum", type=float, default=0.05)
    a = cli.parse_args()
    build(a.cache, a.dest, Kernels(a.library), a.scroll, a.minimum)
