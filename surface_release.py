"""Export corrected turns and an independent sparse review layer for missing support."""

import argparse
from pathlib import Path

import numpy as np
import tifffile

from mates import table
from repair import write_mesh
from sheet_field import Field
from surface_fit import cells, normals
from surface_score import pair
from turn_test import reference


def unsupported(field, q, n):
    """At most three native voxels perpendicular to the mesh, in either direction."""
    return field.sample(q, n, half=1, step=3).max(-1) < 64


def review(field, mesh):
    """Flag a gap across a mesh edge. Keep both endpoints in the actual export."""
    n = normals(mesh)
    valid = mesh[..., 2] > 0
    empty = np.zeros(valid.shape, bool)
    empty[valid] = unsupported(field, mesh[valid], n[valid])
    risk = np.zeros(valid.shape, "u1")
    for axis in (0, 1):
        a, b = np.s_[:-1, :], np.s_[1:, :]
        if axis:
            a, b = a[::-1], b[::-1]
        check = valid[a] & valid[b] & (empty[a] | empty[b])
        left, right = mesh[a][check], mesh[b][check]
        mid = (left + right) * 0.5
        direction = n[a][check] + n[b][check]
        direction /= np.maximum(0.001, np.linalg.norm(direction, axis=1, keepdims=True))
        gap = unsupported(field, mid, direction)
        for sl in (a, b):
            risk[sl][check] |= gap.astype("u1") << axis
    return risk


def reversals(before, after):
    """Count complete triangles whose normals rotate by at least 90 degrees."""
    use = cells(before)

    def faces(q):
        a, b, c, d = (v[use] for v in (q[:-1, :-1], q[:-1, 1:], q[1:, :-1], q[1:, 1:]))
        return np.cross(b - a, d - a), np.cross(d - a, c - a)

    count = flat = 0
    for a, b in zip(faces(before), faces(after), strict=True):
        valid = (a * a).sum(1) > 0
        flat += int((~valid).sum())
        count += int((valid & ((a * b).sum(1) <= 0)).sum())
    return count, flat


def release(field, root, fits, dest, turns):
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in turns:
        name = f"PHerc0139_t{i:03d}"
        before, after = pair(root, fits, i)
        risk = review(field, after)
        original = tifffile.imread(root / name / "mark.tif")
        if original.shape != risk.shape:
            raise ValueError("Missing source marks")
        write_mesh(
            dest / name,
            after,
            {"volume_id": "20250728140407", "voxel_size": 9.362},
            scale=1 / 16,
        )
        if not np.array_equal(reference(dest, name), after):
            raise OSError("TIFXYZ verification failed")
        for channel, values in [("review", risk), ("source-mark", original)]:
            tifffile.imwrite(
                dest / name / (channel + ".tif"),
                values,
                compression="deflate",
                metadata=None,
            )
        ok = after[..., 2] > 0
        flipped, flat = reversals(before, after)
        rows.append(
            {
                "turn": i,
                "vertices": int(ok.sum()),
                "source_marks": int((ok & (original != 1)).sum()),
                "review": int((risk > 0).sum()),
                "extra": int(((risk > 0) & (original == 1)).sum()),
                "reversals": flipped,
                "source_degenerate": flat,
            }
        )
        if i % 5 == 0:
            print(rows[-1], flush=True)
    table(dest / "report.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["field", "lib", "turns", "fits", "dest"]:
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    release(Field(a.field, a.lib), a.turns, a.fits, a.dest, range(1, 119))
