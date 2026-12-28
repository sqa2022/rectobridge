"""Stream the PHerc0139 surface prediction through the radial tracer."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
from numcodecs import blosc

from prepare import HOST, get
from radial import SCAN, Grid, Kernels, credit, decode, patches, save

SHAPE = (5244, 1656, 1656)
STEP = 192
DEPTH = 28
OVERLAP = 24
GRID = Grid(0, 8, 768)
RADII = 5056
SOURCE = f"PHerc0139/representations/predictions/surfaces/{SCAN}-surface-20260413222639-surface-m7-L0-th0.2.zarr/2/"
MANIFEST = Path(__file__).parent / "results" / "height-inputs.csv"


def manifest(path=MANIFEST):
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in "zyx")
            if key in out or not all(
                0 <= i * STEP < n for i, n in zip(key, SHAPE, strict=True)
            ):
                raise ValueError("Invalid brick")
            out[key] = (int(r["bytes"]), r["sha256"])
    if len(out) != 1081:
        raise ValueError("Incomplete source list")
    return out


def brick(cache, key, info, fetch):
    path = cache / "_".join(map(str, key))
    length, digest = info
    if not path.exists() and fetch:
        data = get(HOST + SOURCE + "/".join(map(str, key)))
        if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed source {key}")
        with path.open("xb") as f:
            f.write(data)
    data = path.read_bytes()
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Bad block {key}")
    return decode(path)


def sample(kernel, cache, files, z, fetch):
    height = min(STEP, SHAPE[0] - z * STEP)
    v = np.zeros((height, *SHAPE[1:]), dtype="u1")
    for key, info in files.items():
        if key[0] != z:
            continue
        _, y, x = key
        dst = v[:, STEP * y : STEP * (y + 1), STEP * x : STEP * (x + 1)]
        data = brick(cache, key, info, fetch)
        dst[:] = data[:height, : dst.shape[1], : dst.shape[2]]
    if z == 0:
        v[0] = 0  # zero denotes missing in TIFXYZ
    return kernel.sample(v, (GRID.cx / 4, GRID.cy / 4), 2 * GRID.angles, RADII, 4)


def windows(planes):
    """Read each packed slab once. Adjacent windows share 24 vertex rows."""
    it = iter(planes)
    current = next(it)
    head = current[:0]
    start = 0
    for nxt in it:
        yield start - len(head), np.concatenate((head, current, nxt[:OVERLAP]))
        head = current[-OVERLAP:].copy()
        start += len(current)
        current = nxt
    yield start - len(head), np.concatenate((head, current))


def run(kernel, cache, out, files, fetch=False):
    blosc.set_nthreads(1)
    cache.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    planes = (sample(kernel, cache, files, z, fetch) for z in range(DEPTH))
    trace_windows(kernel, planes, out)


def trace_windows(kernel, planes, out, start=0, selected=range(DEPTH), native=False):
    clock = time.monotonic()
    for i, (offset, v) in enumerate(windows(planes), start):
        if i not in selected:
            continue
        offset += start * STEP
        dest = out / f"window-{i:02d}.zip"
        if dest.exists():
            raise FileExistsError(dest)
        grid = Grid(offset * 4, GRID.dz, GRID.angles)
        groups = kernel.trace(v, grid, minimum=110, cost_limit=84, capacity=210)
        source = {
            **credit(),
            "level": 2,
            "blocks": MANIFEST.name,
            "interpolation": "bilinear",
            "z_stop": 4 * (offset + len(v)),
            "window": i,
            "cost_limit": 84,
        }
        if native:
            source.update(
                native="radial-blocks.csv",
                interpolation="native nearest, bilinear elsewhere",
            )
        meta = save(dest, grid, patches(groups, grid, 0.12), source)
        del groups, v
        print(
            i,
            grid.first_z,
            source["z_stop"],
            len(meta["sheets"]),
            round(meta["cm2"], 2),
            round(time.monotonic() - clock, 2),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--fetch", action="store_true")
    a = cli.parse_args()
    run(Kernels(a.library), a.cache / "PHerc0139", a.out, manifest(), a.fetch)
