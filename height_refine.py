"""Substitute the original M7 values before the radial peak and link search."""

import argparse
from pathlib import Path

import numpy as np
from numcodecs import blosc

from height import GRID, STEP, brick, manifest, sample, trace_windows
from radial import Kernels
from radial_scan import FIRST, MANIFEST, RADII, STOP, blocks, lattice

# Each coarse brick spans four native brick layers. Pad for window halos.
LOW = FIRST // 4 - 1
HIGH = (STOP - 1) // 4 + 2


def overlay(packed, layer, native, sources, cells):
    """Keep coarse samples outside the volume of the published native sweep."""
    for z in range(max(4 * layer, FIRST), min(4 * (layer + 1), STOP)):
        offset = (z % 4) * (STEP // 4)
        target = packed[offset : offset + STEP // 4, :, : RADII // 8]
        buf = np.unpackbits(target, axis=2).reshape(len(target), -1)
        for (y, x), (ids, ij) in cells.items():
            key = z, y, x
            if key in sources:
                raw = brick(native, key, sources[key], False)
                buf[:, ids] = raw[::4].reshape(STEP // 4, -1)[:, ij] > 0
        target[:] = np.packbits(
            buf.reshape(len(target), 2 * GRID.angles, RADII), axis=2
        )
    return packed


def run(kernel, cache, native, out):
    blosc.set_nthreads(1)
    out.mkdir(exist_ok=True, parents=True)
    cells = lattice()
    sources = blocks(MANIFEST)
    files = manifest()

    def slabs():
        for z in range(LOW, HIGH):
            v = sample(kernel, cache, files, z, False)
            yield overlay(v, z, native, sources, cells)

    trace_windows(
        kernel, slabs(), out, start=LOW, selected=range(LOW + 1, HIGH - 1), native=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "native", "out"]:
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    a = cli.parse_args()
    run(Kernels(a.library), a.cache / "PHerc0139", a.native, a.out)
