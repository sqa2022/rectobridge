"""Refine a turn at half pitch and distinguish extrapolated UV nodes in the export."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
import tifffile

from mates import table
from radial import area_cm2
from repair import write_mesh
from turn_test import reference

SCROLLS = {
    "PHerc0139": ("20250728140407", 9.362, 16, range(1, 119)),
    "PHerc1451": ("20260319101107", 2.399, 64, range(8, 90)),
    "PHerc0332": ("20251211183505", 2.399, 64, range(1, 63)),
    "PHerc0842": ("20250329125042", 7.91, 16, range(45, 150)),
    "PHercParis4": ("20260411134726", 2.4, 64, range(12, 145)),
}


class Refinement:
    def __init__(self, path):
        fn = ct.CDLL(str(Path(path).resolve(strict=True))).refine_grid
        p, i = ct.c_void_p, ct.c_int
        fn.argtypes = [p, i, i, ct.c_float, i, i, i, p, p]
        fn.restype = i
        self.fn = fn

    def refine(self, q, pitch, steps=2, *, cubic=True, sharpen=True):
        q = np.ascontiguousarray(q, dtype="f4")
        if q.ndim != 3 or q.shape[2] != 3 or not np.isfinite(q).all():
            raise ValueError("Expected a finite grid of XYZ triplets")
        h, w = q.shape[:2]
        if (
            min(h, w) < 2
            or max(h, w) > 32000
            or h * w > 32_000_000
            or steps not in range(4)
        ):
            raise ValueError("Invalid grid size or step count")
        out = np.empty((2 * h - 1, 2 * w - 1, 3), "f4")
        added = np.empty((h, w), "u1")
        if not self.fn(
            q.ctypes.data,
            h,
            w,
            pitch,
            steps,
            cubic,
            sharpen,
            out.ctypes.data,
            added.ctypes.data,
        ):
            raise ValueError("Unable to refine grid")
        return out, added


def anchored(kernel, q, pitch):
    """Subdivide the NW–SE triangles without moving any input face."""
    grid, added = kernel.refine(q, pitch, 2, cubic=False, sharpen=False)
    # Each original diagonal remains the common edge of the two submeshes.
    # The separable pass has already masked incomplete quads.
    centre = grid[1::2, 1::2]
    for y in range(0, len(centre), 128):
        rows = slice(2 * y, 2 * (y + 128), 2)
        mid = (grid[:-2, :-2][rows, ::2] + grid[2:, 2:][rows, ::2]) * 0.5
        block = centre[y : y + 128]
        np.copyto(block, mid, where=block[..., 2:] > 0)
    return grid, added


def export(source, dest, scroll, kernel, mode):
    scan, um, pitch, turns = SCROLLS[scroll]
    meta = {"volume_id": scan, "voxel_size": um}
    for i in turns:
        name = f"{scroll}_t{i:03}"
        q = reference(source, name)
        valid = (q > 0).all(-1)
        q[~valid] = -1
        if mode == "anchored":
            grid, added = anchored(kernel, q, pitch)
        else:
            grid, added = kernel.refine(
                q,
                pitch,
                2 if mode == "rim" else 0,
                cubic=mode != "linear",
                sharpen=mode == "rim",
            )
        folder = dest / name
        write_mesh(folder, grid, meta, scale=2 / pitch)
        if not np.array_equal(grid, reference(dest, name)):
            raise OSError(f"Round trip failed on {name}")
        # The extension pass is stored on the coarse lattice. A midpoint
        # inherits support from both endpoints, a cell centre from all four.
        tifffile.imwrite(
            folder / "growth.tif", added, metadata=None, compression="deflate"
        )
        yield {
            "turn": i,
            "original": int(valid.sum()),
            "first": int((added == 1).sum()),
            "second": int((added == 2).sum()),
            "dense": int((grid[..., 2] > 0).sum()),
            "input_cm2": area_cm2(q, um),
            "output_cm2": sum(
                area_cm2(grid[y : y + 129], um) for y in range(0, len(grid) - 1, 128)
            ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll", choices=SCROLLS)
    for arg in ("source", "library", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--mode", choices=["rim", "cubic", "linear", "anchored"], default="rim"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in export(a.source, a.out, a.scroll, Refinement(a.library), a.mode):
        rows.append(row)
        if len(rows) % 10 == 0:
            print(row, flush=True)
    table(a.out / "grid.csv", rows)
