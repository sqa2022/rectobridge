"""Trace the centre of a stack in Cartesian sections, including both height cuts."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bands import manifest
from radial import Kernels, decode
from slab import save, unwrap
from tower import stack


def crop(parts, cy, cx, side):
    if not 32 <= side <= 1152 or side % 2:
        raise ValueError("Use an even width in [32,1152] mask pixels")
    base = np.array([cy, cx], int) // 4 - side // 2
    if (base < 0).any() or np.any(base + side > 13 * 192):
        raise ValueError("Crop runs off the mask grid")
    out = np.zeros((192 * len(parts), side, side), "u1")
    for i, group in enumerate(parts):
        for path, y, x in group:
            a = np.array([y, x]) * 192 - base
            lo = np.maximum(a, 0)
            hi = np.minimum(a + 192, side)
            if (lo < hi).all():
                p, q = lo - a, hi - a
                out[192 * i : 192 * (i + 1), lo[0] : hi[0], lo[1] : hi[1]] = decode(
                    path
                )[:, p[0] : q[0], p[1] : q[1]]
    return base * 4, out


def build(path, cache, library, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(path) as pack:
        doc = json.loads(pack.read("index.json"))
    src, g = doc["source"], doc["grid"]
    bands = src["bands"]
    scroll, first = stack(bands)
    if not src["scan"].startswith(scroll + " ") or g["first_z"] != first * 768:
        raise ValueError("Expected matching stack origin and source")
    groups = [group for band in bands for group in manifest(cache, band)]
    (y, x), v = crop(groups, g["cy"], g["cx"], 768)
    origin = [first * 768, int(y), int(x)]
    print(origin, v.shape, flush=True)
    parts = unwrap(v, g["voxel_um"], Kernels(library), 0.12, limit=84)
    return save(dest, origin, parts, {"scan": src["scan"], "bands": bands, "level": 2})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    a = cli.parse_args()
    items = build(a.source, a.cache, a.library, a.dest)["sheets"]
    print(len(items), sum(t["cm2"] for t in items), max(t["cm2"] for t in items))
