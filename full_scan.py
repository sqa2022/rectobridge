"""Trace a complete M7 scan in overlapping angular sectors, one at a time."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from numcodecs import blosc

from bands import REGIONS
from radial import (
    MAX_RADII,
    Grid,
    Kernels,
    Patch,
    area_cm2,
    connected,
    credit,
    decode,
    patches,
    save,
)

BLOCK = 192
REGIONS_USED = {
    "PHerc0125": (5210, 2097, 2097),
    "PHerc0191": (4745, 2097, 2097),
    "PHerc0257": (4718, 2097, 2097),
    "PHerc0268": (3709, 3037, 3037),
    "PHerc0306B": (3975, 2213, 2213),
    "PHerc0343": (4500, 2149, 2149),
    "PHerc0800": (6075, 2467, 2467),
    "PHerc0813": (4249, 1987, 1987),
    "PHerc0826": (4230, 2043, 2043),
    "PHerc1218": (5812, 1899, 1899),
    "PHerc1447": (6075, 2086, 2086),
    "PHerc0139": (5244, 1656, 1656),
    "PHerc0175A": (3187, 2341, 2341),
    "PHerc0175B": (3975, 2404, 2404),
    "PHerc0846A": (3505, 1932, 1932),
    "PHerc0490B": (2662, 2086, 2086),
    "PHerc0358": (3686, 1946, 1946),
    "PHerc0814": (4848, 1446, 1446),
    "PHerc1203": (4745, 1711, 1711),
    "PHerc1545": (5241, 1877, 1877),
    "PHerc0211": (4854, 1987, 1987),
    "PHerc0841": (4850, 1926, 1926),
}
HALO = 8


def inputs(folder, index, shape):
    """An absent object is distinct from an incomplete download."""
    records = defaultdict(list)
    for name, (size, etag) in json.loads(index.read_bytes()).items():
        z, y, x = map(int, name.split("/"))
        if any(not 0 <= i * BLOCK < n for i, n in zip((z, y, x), shape, strict=True)):
            raise ValueError(f"Out of bounds: {name}")
        path = folder / f"{z}_{y}_{x}"
        data = path.read_bytes()
        if (
            len(data) != size
            or hashlib.md5(data, usedforsecurity=False).hexdigest() != etag
        ):
            raise ValueError(f"Changed prediction: {path}")
        records[z].append((path, y, x))
    if not records:
        raise ValueError("Empty inventory")
    return records


def centre(records, scale):
    """Centroid of active XY projections. No seed or reference mesh required."""
    n = sx = sy = 0
    for group in records.values():
        for path, y, x in group:
            v = decode(path)
            j, i = np.nonzero(v[::16].any(0))
            sx += int(i.sum()) + len(i) * BLOCK * x
            sy += int(j.sum()) + len(j) * BLOCK * y
            n += len(i)
    if not n:
        raise ValueError("Mask empty")
    return round(sx / n) * scale, round(sy / n) * scale


def polar(lib, records, grid, shape, scale, radii, step):
    """Bound peak memory separately from the size of the scan."""
    depth, h, w = shape
    if grid.dz % (2 * scale) or BLOCK % step or step % (grid.dz // scale):
        raise ValueError("Incompatible depth stride")
    stride = grid.dz // (2 * scale)
    for z in range((depth + BLOCK - 1) // BLOCK):
        for start in range(0, min(BLOCK, depth - z * BLOCK), step):
            stop = min(start + step, depth - z * BLOCK)
            out = np.zeros(((stop - start + stride - 1) // stride, h, w), "u1")
            for f, y, x in records[z]:
                dst = out[:, y * BLOCK : (y + 1) * BLOCK, x * BLOCK : (x + 1) * BLOCK]
                dst[:] = decode(f)[start:stop:stride, : dst.shape[1], : dst.shape[2]]
            if z == start == 0:
                out[0] = 0
            if len(out) % 2:
                out = np.pad(out, ((0, 1), (0, 0), (0, 0)))
            yield lib.sample(
                out, (grid.cx / scale, grid.cy / scale), 2 * grid.angles, radii, scale
            )


def sectors(planes, num, work):
    """Spool sectors to disk. The two copies of each overlap use identical bytes."""
    for j, packet in enumerate(planes):
        width = packet.shape[1] // num
        for i in range(num):
            cols = (
                np.arange(i * width - 2 * HALO, (i + 1) * width + 2 * HALO)
                % packet.shape[1]
            )
            raw = np.ascontiguousarray(packet[:, cols])
            data = blosc.compress(raw, b"zstd", 1, shuffle=0)
            with (work / f"{i}-{j}.bin").open("xb") as f:
                f.write(data)
        if j % 8 == 0:
            print("reslice", j, flush=True)
    return j + 1


def crop(p, grid, start, width, mins):
    lo = max(HALO - p.column, 0)
    hi = min(HALO + width - p.column, p.radius.shape[1])
    if hi <= lo + 1:
        return
    window = p.radius[:, lo:hi]
    for dr, dc, r in connected(np.where(window > 0, window.astype("f"), np.nan)):
        if np.count_nonzero(r) < 48:
            continue
        q = Patch(p.row + dr, start + p.column + lo - HALO + dc, r.astype("u2"))
        a = area_cm2(q.xyz(grid), grid.voxel_um)
        if a >= mins:
            yield q, a


def trace_sector(i, library, grid, work, count, parts, depth, radii, min_area):
    lib = Kernels(library)
    blosc.set_nthreads(1)
    width = grid.angles // count
    local = replace(grid, angles=width + 2 * HALO)
    shape = (depth, 2 * local.angles, radii // 8)
    data = np.empty(shape, "u1")
    h = 0
    for j in range(parts):
        block = blosc.decompress((work / f"{i}-{j}.bin").read_bytes())
        a = np.frombuffer(block, "u1").reshape(-1, *shape[1:])
        data[h : h + len(a)] = a
        h += len(a)
    if h != depth:
        raise ValueError("Incorrect height")
    groups = lib.trace(data, local, minimum=80, cost_limit=84, capacity=256)
    del data
    for points in groups:
        # Radius regularization uses the global angular pitch before clipping.
        row, col = np.divmod(points[:, 0], local.angles)
        points[:, 0] = row * grid.angles + col
    return [
        piece
        for patch, _ in patches(groups, grid, 0)
        for piece in crop(patch, grid, i * width, width, min_area)
    ]


def trace(library, grid, work, count, parts, depth, radii, min_area, workers=1):
    job = partial(
        trace_sector,
        library=library,
        grid=grid,
        work=work,
        count=count,
        parts=parts,
        depth=depth,
        radii=radii,
        min_area=min_area,
    )
    if workers == 1:
        for i in range(count):
            yield from job(i)
            print("sector", i + 1, count, flush=True)
    else:
        # Ordered output, at most one live batch per worker.
        with ProcessPoolExecutor(max_workers=workers) as executor:
            jobs = {i: executor.submit(job, i) for i in range(min(count, workers))}
            for i in range(count):
                yield from jobs.pop(i).result()
                if i + workers < count:
                    jobs[i + workers] = executor.submit(job, i + workers)
                print("sector", i + 1, count, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["cache", "index", "library", "out"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("scroll", choices=REGIONS_USED)
    parser.add_argument("--scale", type=int, choices=(2, 4), default=4)
    parser.add_argument("--angles", type=int, default=1536)
    parser.add_argument("--dz", type=int, choices=(8, 16), default=8)
    parser.add_argument("--sectors", type=int, default=32)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    a = parser.parse_args()
    if not 2 <= a.sectors <= 128 or a.angles % a.sectors or a.angles // a.sectors < 24:
        parser.error("Use equal sectors of at least 24 rays")
    shape = REGIONS_USED[a.scroll]
    if a.scale == 2:
        if a.scroll != "PHerc0139":
            parser.error("Only PHerc0139 has a half-resolution manifest")
        shape = 10487, 3311, 3311
    blosc.set_nthreads(1)
    start = time.monotonic()
    records = inputs(a.cache, a.index, shape)
    cx, cy = centre(records, a.scale)
    grid = Grid(0, a.dz, a.angles, cx, cy, REGIONS[a.scroll]["pitch"])
    print(grid, flush=True)
    radii = (
        int(
            np.ceil(
                np.hypot(
                    max(cx, shape[2] * a.scale - cx), max(cy, shape[1] * a.scale - cy)
                )
                / 64
            )
        )
        * 64
    )
    if radii > MAX_RADII:
        raise ValueError("XY extent too large")
    lib = Kernels(a.library)
    work = a.out / "sectors"
    work.mkdir(parents=True, exist_ok=False)
    packets = polar(lib, records, grid, shape, a.scale, radii, 96)
    count = sectors(packets, a.sectors, work)
    depth = 2 * ((shape[0] * a.scale + grid.dz - 1) // grid.dz)
    src = dict(
        credit(),
        scan=a.scroll + " " + REGIONS[a.scroll]["scan"],
        scale=a.scale,
        depth=shape[0],
        z_stop=shape[0] * a.scale,
        sectors=a.sectors,
        halo=HALO,
        blocks=sum(map(len, records.values())),
    )
    output = trace(
        a.library, grid, work, a.sectors, count, depth, radii, 0.065, a.workers
    )
    result = save(a.out / "charts.zip", grid, output, src)
    print(
        "CM2",
        len(result["sheets"]),
        result["cm2"],
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    main()
