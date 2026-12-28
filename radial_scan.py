"""Extend a radial sweep over a sparse cache of original-resolution M7 bricks."""

import argparse
import csv
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from numcodecs import blosc

from radial import SIDE, Grid, Kernels, credit, decode, patches, save

FIRST, STOP = 7, 45
GRID = Grid(FIRST * SIDE, 12, 768)
RADII = 2560
MANIFEST = Path(__file__).parent / "results" / "radial-blocks.csv"


def lattice(*, coordinates=np.float64):
    """For each XY brick, pairs of angular-grid indices and in-brick offsets."""
    t = np.arange(GRID.angles * 2) * 2 * np.pi / (GRID.angles * 2)
    r = np.arange(RADII)

    def indices(center, direction):
        pos = center + direction[:, None] * r
        return np.rint(pos.astype(coordinates, copy=False)).astype("i4").ravel()

    x = indices(GRID.cx, np.sin(t))
    y = indices(GRID.cy, np.cos(t))
    keys = y // SIDE * 128 + x // SIDE
    offsets = y % SIDE * SIDE + x % SIDE
    order = np.argsort(keys, kind="stable")
    parts = np.split(order, 1 + np.flatnonzero(np.diff(keys[order])))
    return {divmod(int(keys[i[0]]), 128): (i.astype("i4"), offsets[i]) for i in parts}


def write_manifest(root, dest):
    keys = sorted(lattice())
    with dest.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["z", "y", "x", "bytes", "sha256"])
        for z in range(FIRST, STOP):
            for y, x in keys:
                path = root / f"{z}_{y}_{x}"
                if path.is_file():
                    data = path.read_bytes()
                    out.writerow([z, y, x, len(data), sha256(data).hexdigest()])


def blocks(manifest):
    with manifest.open(newline="") as f:
        return {
            (int(r["z"]), int(r["y"]), int(r["x"])): (int(r["bytes"]), r["sha256"])
            for r in csv.DictReader(f)
        }


def slab(z, table, files, root, fetch):
    from prepare import get
    from ripple import M7

    step = GRID.dz // 2
    shape = SIDE // step, 2 * GRID.angles, RADII
    buf = np.zeros((shape[0], shape[1] * shape[2]), "u1")
    for (y, x), (indices, offsets) in table.items():
        key = z, y, x
        if key not in files:
            continue
        count, digest = files[key]
        path = root / f"{z}_{y}_{x}"
        if not path.exists() and fetch:
            data = get(f"{M7}/{z}/{y}/{x}") if count else b""
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Changed source {key}")
            with path.open("xb") as f:
                f.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected brick {key}")
        raw = decode(path).reshape(SIDE, -1)
        buf[:, indices] = raw[::step, offsets]
    return np.packbits(buf.reshape(shape), axis=-1)


def sweep(cache, fetch=False, manifest=MANIFEST):
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
    meta = blocks(manifest)
    table = lattice()
    h = SIDE // (GRID.dz // 2)
    out = np.empty(((STOP - FIRST) * h, 2 * GRID.angles, RADII // 8), "u1")
    for j, z in enumerate(range(FIRST, STOP)):
        out[j * h : (j + 1) * h] = slab(z, table, meta, cache, fetch)
        print(f"M7 slab {j + 1}/{STOP - FIRST}", flush=True)
    return out


def run(kernel, data, archive):
    groups = kernel.trace(data, GRID, minimum=320)
    del data
    source = {
        **credit(),
        "level": 0,
        "blocks": MANIFEST.name,
        "interpolation": "nearest",
        "z_stop": STOP * SIDE,
    }
    return save(archive, GRID, patches(groups, GRID), source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    blosc.set_nthreads(1)
    t = time.monotonic()
    meta = run(Kernels(a.library), sweep(a.cache, a.fetch), a.out)
    print(
        f"{len(meta['sheets'])} pieces, {meta['cm2']:.2f} cm^2, {time.monotonic() - t:.2f} s"
    )


if __name__ == "__main__":
    main()
