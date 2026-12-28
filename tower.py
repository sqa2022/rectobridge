"""Trace a stack of full-width bands in a single polar coordinate system."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from numcodecs import blosc

from bands import BANDS, RADII, REGIONS, assemble, center, manifest
from radial import Grid, Kernels, credit, patches, save


def stack(bands):
    if not bands:
        raise ValueError("Select at least one band")
    regions = [BANDS[b] for b in bands]
    scroll, first = regions[0]
    if any(r != (scroll, first + 2 * i) for i, r in enumerate(regions)):
        raise ValueError("Use adjacent bands from one scroll in scan order")
    return scroll, first


def pack_slabs(lib, parts, grid, count):
    """Keep sectors compressed in memory while the next mask slab is read."""
    if count < 2 or grid.angles % count:
        raise ValueError("Sectors must have the same width")
    buffers = [[] for _ in range(count)]
    for index, group in enumerate(parts):
        polar = lib.sample(
            assemble(group), (grid.cx / 4, grid.cy / 4), 2 * grid.angles, RADII, 4
        )
        for buf, sector in zip(buffers, np.split(polar, count, axis=1), strict=True):
            buf.append(
                blosc.compress(np.ascontiguousarray(sector), b"zstd", 1, shuffle=0)
            )
        del sector, polar
        print(
            "mask slab",
            index + 1,
            len(parts),
            sum(sum(map(len, b)) for b in buffers),
            flush=True,
        )
    return buffers


def columns(lib, buffers, grid):
    """Trace every column over the full height. Remap to uncut angular indices."""
    width = grid.angles // len(buffers)
    section = replace(grid, angles=width)
    for i, buf in enumerate(buffers):
        packet = np.empty((len(buf) * 192, width * 2, RADII // 8), "u1")
        for k, b in enumerate(buf):
            packet[k * 192 : k * 192 + 192] = np.frombuffer(
                blosc.decompress(b), "u1"
            ).reshape(192, width * 2, -1)
        buf.clear()
        groups = lib.trace(packet, section, minimum=110, cost_limit=84, capacity=248)
        del packet
        for peaks in groups:
            row, col = np.divmod(peaks[:, 0], width)
            peaks[:, 0] = row * grid.angles + col + i * width
        yield from patches(groups, grid, 0.12)
        print("sector", i + 1, len(buffers), len(groups), flush=True)
        del groups


def build(lib, cache, dest, bands, angles, count, fetch=False):
    scroll, first = stack(bands)
    if dest.exists():
        raise FileExistsError(dest)
    if (
        count < 2
        or not 32 <= angles // count <= 768
        or angles % count
        or len(bands) * 192 * (angles // count) > 160000
    ):
        raise ValueError("Split a large run into more equal sectors")
    parts = [group for name in bands for group in manifest(cache, name, fetch)]
    region = REGIONS[scroll]
    grid = Grid(first * 768, 8, angles, *center(parts), region["pitch"])
    info = dict(
        credit(),
        scan=scroll + " " + region["scan"],
        level=2,
        z_stop=(first + len(parts)) * 768,
        bands=bands,
        sectors=count,
        method="common centre of mask projections across all input slabs",
    )
    print(grid, flush=True)
    buffers = pack_slabs(lib, parts, grid, count)
    return save(dest, grid, columns(lib, buffers, grid), info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--band", nargs="+", choices=BANDS, default=list(BANDS)[:3])
    cli.add_argument("--angles", type=int, default=1536)
    cli.add_argument("--sectors", type=int, default=6)
    cli.add_argument("--fetch", action="store_true")
    a = cli.parse_args()
    blosc.set_nthreads(1)
    record = build(
        Kernels(a.library), a.cache, a.out, a.band, a.angles, a.sectors, a.fetch
    )
    print(len(record["sheets"]), record["cm2"], max(s["cm2"] for s in record["sheets"]))
