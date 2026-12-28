"""Unwrap full-width height bands using M7 projections to set the radial origin."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc

from prepare import HOST, get
from radial import Grid, Kernels, credit, decode, patches, save
from survey import ROOT

REGIONS = {
    r["scroll"]: r for r in json.loads((ROOT / "survey-boxes.json").read_bytes())
}
BANDS = {
    f"{s}_z{768 * z}-{768 * (z + 2)}": (s, z)
    for s, zs in (("PHerc0175A", [7, 9, 11]), ("PHerc0800", [7]))
    for z in zs
}
RADII = 5504


def manifest(cache, band, fetch=False):
    scroll, start = BANDS[band]
    tag = REGIONS[scroll]["m7"]
    parts = [[], []]
    with (ROOT / "band-blocks.csv").open() as stream:
        for r in csv.DictReader(stream):
            z, y, x = (int(r[k]) for k in "zyx")
            if r["scroll"] != scroll or not start <= z < start + 2:
                continue
            if not (0 <= y < 13 and 0 <= x < 13):
                raise ValueError("Bad block index")
            path = cache / scroll / f"{z}_{y}_{x}"
            if not path.exists() and fetch:
                data = get(HOST + f"{tag}/{z}/{y}/{x}")
                if hashlib.sha256(data).hexdigest() != r["sha256"]:
                    raise ValueError("Changed mask data")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"Bad mask at {path}")
            parts[z - start].append((path, y, x))
    if not all(parts):
        raise ValueError("Missing height block")
    return parts


def center(parts):
    """Centroid of the occupied pixels on each of two vertical projections."""
    count = mx = my = 0
    for group in parts:
        for path, y, x in group:
            j, i = np.nonzero(decode(path)[::16].any(0))
            count += len(j)
            my += int((j + y * 192).sum())
            mx += int((i + x * 192).sum())
    if not count:
        raise ValueError("Empty projections")
    return round(mx / count) * 4, round(my / count) * 4


def assemble(group):
    mask = np.zeros((192, 13 * 192, 13 * 192), "u1")
    for path, y, x in group:
        mask[:, y * 192 : y * 192 + 192, x * 192 : x * 192 + 192] = decode(path)
    return mask


def unroll(lib, parts, grid):
    pack = np.empty((384, 2 * grid.angles, RADII // 8), "u1")
    for i, group in enumerate(parts):
        pack[i * 192 : i * 192 + 192] = lib.sample(
            assemble(group), (grid.cx / 4, grid.cy / 4), 2 * grid.angles, RADII, 4
        )
    return pack


def sectors(lib, polar, grid):
    """Pass one half at a time to the peak tracker. Keep full angular indices."""
    step = grid.angles // 2
    half = Grid(grid.first_z, grid.dz, step, grid.cx, grid.cy, grid.voxel_um)
    for offset in (0, step):
        sector = polar[:, 2 * offset : 2 * (offset + step)]
        groups = lib.trace(sector, half, minimum=110, cost_limit=84, capacity=240)
        for peak in groups:
            peak[:, 0] += step * (peak[:, 0] // step) + offset
        yield from patches(groups, grid, 0.12)
        del groups


def trace(lib, parts, band, out, *, fine=False):
    scroll, z = BANDS[band]
    region = REGIONS[scroll]
    grid = Grid(z * 768, 8, 1536 if fine else 768, *center(parts), region["pitch"])
    polar = unroll(lib, parts, grid)
    info = dict(
        credit(),
        scan=scroll + " " + region["scan"],
        level=2,
        z_stop=(z + 2) * 768,
        method="centroid of surface projections",
    )
    if fine:
        info["method"] += ", 2 sectors"
        return save(out, grid, sectors(lib, polar, grid), info)
    groups = lib.trace(polar, grid, minimum=110, cost_limit=84, capacity=238)
    del polar
    return save(out, grid, patches(groups, grid, 0.12), info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--fine", action="store_true", help="Trace two half turns at double resolution"
    )
    parser.add_argument("--band", nargs="+", choices=BANDS, default=list(BANDS))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    kernel = Kernels(args.library)
    blosc.set_nthreads(1)
    for key in args.band:
        path = args.dest / (key + ("-fine.zip" if args.fine else "-rad.zip"))
        if path.exists():
            raise FileExistsError(path)
        parts = manifest(args.cache, key, args.fetch)
        info = trace(kernel, parts, key, path, fine=args.fine)
        print(key, len(info["sheets"]), round(info["cm2"], 2), flush=True)
