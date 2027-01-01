"""Refit a single surface to the local M7 response without using evaluation points."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from numcodecs import blosc

from full_scan import BLOCK, inputs
from radial import decode
from repair import write_mesh
from rim import SCROLLS
from turn_test import reference

SHAPE = (10487, 3311, 3311)
STRIDE = BLOCK**3 // 8


def pack(cache, index, folder, shape=SHAPE):
    """One bit per predicted voxel. Missing bricks have a separate address."""
    blosc.set_nthreads(1)
    records = inputs(cache, index, shape)
    lookup = np.full(tuple((v + BLOCK - 1) // BLOCK for v in shape), -1, "<i4")
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "paper.bin").open("xb") as out:
        for z in sorted(records):
            for path, y, x in records[z]:
                lookup[z, y, x] = out.tell() // STRIDE
                out.write(np.packbits(decode(path) >= 128))
    np.save(folder / "lookup.npy", lookup)


class Contact:
    def __init__(self, folder, library, shape=SHAPE):
        self.fn = ct.CDLL(str(library.resolve(strict=True))).contact
        p, i = ct.c_void_p, ct.c_int
        self.fn.argtypes = [p, p, i, i, i, i, p, i, i, p]
        self.bits = np.memmap(folder / "paper.bin", mode="r", dtype="u1")
        self.keys = np.ascontiguousarray(np.load(folder / "lookup.npy"), dtype="i4")
        if (
            self.keys.shape != tuple((v + BLOCK - 1) // BLOCK for v in shape)
            or self.keys.min() < -1
            or (1 + int(self.keys.max())) * STRIDE != len(self.bits)
        ):
            raise ValueError("Invalid block index")

    def fit(self, grid):
        src = np.ascontiguousarray(grid, dtype="f4")
        if (
            src.ndim != 3
            or src.shape[2] != 3
            or not np.isfinite(src).all()
            or min(src.shape[:2]) < 3
        ):
            raise ValueError("Invalid XYZ")
        out = src.copy()
        if not self.fn(
            self.bits.ctypes.data,
            self.keys.ctypes.data,
            *self.keys.shape,
            len(self.bits) // STRIDE,
            src.ctypes.data,
            *src.shape[:2],
            out.ctypes.data,
        ):
            raise ValueError("Invalid mask")
        return out


def apply(folder, library, anchors, out):
    model = Contact(folder, library)
    sc = "PHerc0139"
    scan, um, pitch, turns = SCROLLS[sc]
    for t in turns:
        name = f"{sc}_t{t:03}"
        q = reference(anchors, name)
        fit = model.fit(q)
        if not np.array_equal(q[..., 2] > 0, fit[..., 2] > 0):
            raise ValueError("Invalid support after fitting")
        write_mesh(
            out / name, fit, {"volume_id": scan, "voxel_size": um}, scale=2 / pitch
        )
        delta = np.linalg.norm(fit - q, axis=2)
        yield {
            "turn": t,
            "nodes": int((q[..., 2] > 0).sum()),
            "moved": int((delta > 0).sum()),
            "max_voxels": float(delta.max()),
        }


if __name__ == "__main__":
    from mates import table

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "index", "folder", "library", "anchors", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    pack(a.cache, a.index, a.folder)
    table(a.out / "contact.csv", list(apply(a.folder, a.library, a.anchors, a.out)))
