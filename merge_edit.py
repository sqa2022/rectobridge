"""Apply an exported CT patch to a whole-winding candidate and check its seams."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from adjacent import clean, probes
from layers import SEGMENTS
from repair import read_mesh, write_mesh
from winding import SCALE


def read_patch(path):
    with zipfile.ZipFile(path) as archive:
        review = json.loads(archive.read("selection.json"))
        (name,) = [
            n.removesuffix("/meta.json")
            for n in archive.namelist()
            if n.endswith("/meta.json")
        ]
        meta = json.loads(archive.read(f"{name}/meta.json"))
        if meta.get("uuid") != name or not np.allclose(meta["scale"], SCALE):
            raise ValueError("Unexpected patch metadata")
        planes = [
            tifffile.imread(io.BytesIO(archive.read(f"{name}/{c}.tif"))) for c in "xyz"
        ]
        patch = np.stack(planes, axis=-1)
    return review, patch


def merge(grid, candidate, review, patch, i):
    if review["source"] != SEGMENTS[i] or review["scan"] != "20250728140407":
        raise ValueError("Different source registration")
    if grid.shape != candidate.shape or patch.shape != (49, 49, 3):
        raise ValueError("Unexpected grid size")
    y, x = review["origin"]
    box = np.s_[y : y + 49, x : x + 49]
    mask, _, normals = probes(grid)
    if y < 0 or x < 0 or mask[box].shape != (49, 49) or not mask[box].all():
        raise ValueError("Patch outside the source")
    valid = patch[..., 2] > 0
    if not valid.any() or not np.isfinite(patch).all() or (patch[~valid] != -1).any():
        raise ValueError("Invalid patch coordinates")
    # Detect a flipped grid, a shifted crop or the wrong candidate file.
    n = np.zeros_like(grid)
    n[mask] = normals

    def check(points, origin, direction):
        delta = points - origin
        dist = (delta * direction).sum(axis=-1)
        side = np.linalg.norm(delta - dist[:, None] * direction, axis=-1)
        if not np.isfinite(dist).all() or np.any(
            (dist < 0.99) | (dist > 45.01) | (side > 0.01)
        ):
            raise ValueError("Geometry does not follow this source")

    check(patch[valid], grid[box][valid], n[box][valid])
    ok = candidate[..., 2] > 0
    check(candidate[ok], grid[ok], n[ok])
    result = candidate.copy()
    result[box] = patch
    return clean(result, result[..., 2] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("edit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--winding", type=int, choices=SEGMENTS, default=59)
    args = parser.parse_args()
    grid, meta = read_mesh(args.source, native=False)
    candidate, other = read_mesh(args.candidate, native=False)
    if not all(np.allclose(m["scale"], SCALE) for m in (meta, other)):
        raise ValueError("Expected native PHerc0139 t2 scale")
    review, patch = read_patch(args.edit)
    result = merge(grid, candidate, review, patch, args.winding)
    write_mesh(args.out, result, meta, scale=SCALE)
    print("New candidate vertices", int((result[..., 2] > 0).sum()))


if __name__ == "__main__":
    main()
