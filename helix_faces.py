"""Probe all face centres at rays omitted from the native tracer and the repair."""

import argparse
from pathlib import Path

import numpy as np

from mates import table
from radial import sheets
from radial_scan import FIRST, GRID, MANIFEST, RADII, SIDE, STOP, blocks, lattice, slab


def half_steps(cache):
    inputs = blocks(MANIFEST)
    table = lattice()
    present = np.zeros((STOP, 64, 64), bool)
    for key in inputs:
        present[key] = True
    rows = SIDE // GRID.dz
    raw = np.empty(((STOP - FIRST) * rows, GRID.angles, RADII // 8), np.uint8)
    for j, z in enumerate(range(FIRST, STOP)):
        survey = slab(z, table, inputs, cache, False)
        raw[j * rows : (j + 1) * rows] = survey[1::2, 1::2]
    return raw, present


def faces(p, labels, raw, present):
    # Chunk by rows to avoid materialising native XYZ across the whole strip.
    total = np.zeros((3, 5), np.int64)
    for j in range(0, len(p.radius) - 1, 32):
        r = p.radius[j : j + 33]
        s = labels[j : j + 33]
        valid = r > 0
        good = valid[1:, 1:] & valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:]
        y, x = np.nonzero(good)
        indices = [(y + i, x + k) for i in (0, 1) for k in (0, 1)]
        ids = [s[idx] for idx in indices]
        low = np.minimum.reduce(ids)
        high = np.maximum.reduce(ids)
        group = np.where(low == 0, 2, low != high)
        depth = np.rint(sum(r[idx].astype(np.int32) for idx in indices) / 32).astype(
            np.int32
        )
        col = (x + p.column) % GRID.angles
        row = y + p.row + j
        a = (2 * col + 1) * 2 * np.pi / (2 * GRID.angles)
        dx, dy = np.sin(a), np.cos(a)
        z = (GRID.first_z + row * GRID.dz + GRID.dz // 2) // SIDE
        values = []
        ok = np.ones(len(x), bool)
        for delta in (0, -12, 12):
            d = depth + delta
            ix = np.rint(GRID.cx + d * dx).astype(int) // SIDE
            iy = np.rint(GRID.cy + d * dy).astype(int) // SIDE
            ok &= (d >= 0) & (d < RADII) & present[z, iy, ix]
            d = np.clip(d, 0, RADII - 1)
            values.append((raw[row, col, d // 8] & (128 >> (d % 8))) > 0)
        total[:, 0] += np.bincount(group, minlength=3)
        for k, use in enumerate([ok, *(ok & m for m in values)], 1):
            total[:, k] += np.bincount(group[use], minlength=3)
    return total


def check(folder, cache):
    raw, present = half_steps(cache)
    rows = []
    with np.load(folder / "source.npz") as owners:
        for i, (_, _, p) in enumerate(sheets(folder / "strips.zip", allow_strips=True)):
            if i >= 2:
                break
            data = faces(p, owners[str(i)], raw, present)
            for name, counts in zip(("interior", "chart", "added"), data, strict=True):
                rows.append(
                    {
                        "strip": i,
                        "region": name,
                        **dict(
                            zip(
                                ("total", "available", "center", "inner", "outer"),
                                counts,
                                strict=True,
                            )
                        ),
                    }
                )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = check(args.folder, args.cache)
    table(args.output, rows)
    for r in rows:
        print(
            r["strip"],
            r["region"],
            r["total"],
            round(r["center"] / r["available"] * 100, 3),
        )
