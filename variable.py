"""Fit intervening sheets without assuming one count for an entire bracket."""

import argparse
from pathlib import Path

import numpy as np
import torch

from brackets import contiguous
from infill import WEIGHTS, inputs, load, local_fit
from repair import write_mesh
from turn_test import cm2
from winding import SCALE


def cells(mask):
    return mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]


def folds(base, mesh, inside):
    """Test both triangles against the corresponding normals of the lower sheet."""

    def normals(x):
        a = x[:-1, :-1][inside].astype("f8")
        d = x[1:, 1:][inside] - a
        return (
            np.cross(d, x[1:, :-1][inside] - a),
            np.cross(d, x[:-1, 1:][inside] - a),
        )

    bad = np.zeros_like(inside)
    for u, v in zip(normals(base), normals(mesh), strict=True):
        bad[inside] |= (u * v).sum(1) <= 0
    return bad


def safe_patch(mask, base, directions, depth, minimum):
    """Remove both ends of steep steps and the four corners of inverted cells."""
    bad = np.zeros_like(mask)
    for axis in (0, 1):
        left, right = np.moveaxis(mask, axis, 0), np.moveaxis(bad, axis, 0)
        jump = np.abs(np.diff(np.moveaxis(depth, axis, 0), axis=0)) > 8
        step = jump.any(2) & left[1:] & left[:-1]
        right[:-1] |= step
        right[1:] |= step
    inside = cells(mask & ~bad)
    for d in depth.transpose(2, 0, 1):
        flipped = folds(base, base + directions * d[..., None], inside)
        for dy in (0, 1):
            for dx in (0, 1):
                bad[dy : dy + inside.shape[0], dx : dx + inside.shape[1]] |= flipped
    return contiguous(mask & ~bad, minimum)


def patches(mask, origin, direction, votes, z, quality, threshold=0.6, minimum=64):
    """Emit each count in a separate chart. Keep all its layers together."""
    if not 0 <= threshold <= 1 or minimum < 1:
        raise ValueError("Expected a threshold in [0, 1] and a positive patch size")
    count = votes.argmax(1)
    base = np.zeros((*mask.shape, 3))
    normals = np.zeros_like(base)
    base[mask], normals[mask] = origin, direction
    for k in range(1, 4):
        valid = mask.copy()
        valid[mask] = (
            (count == k)
            & (votes[:, k] >= threshold)
            & (quality[:, :k] >= threshold).all(1)
        )
        if not valid.any():
            continue
        depth = np.full((*mask.shape, k), np.nan)
        depth[mask] = z[:, :k]
        keep = safe_patch(valid, base, normals, depth, minimum)
        if keep.any():
            for j in range(k):
                mesh = np.full(base.shape, -1, "f4")
                mesh[keep] = base[keep] + normals[keep] * depth[keep, j, None]
                yield k, j + 1, mesh, keep


def export(out, name, mask, origin, direction, votes, z, quality):
    rows = []
    for k, j, mesh, keep in patches(mask, origin, direction, votes, z, quality):
        path = out / f"{name}-k{k}-layer{j}.tifxyz"
        write_mesh(path, mesh, scale=SCALE)
        rows.append(
            {
                "file": path.name,
                "count": k,
                "slot": j,
                "vertices": int(keep.sum()),
                "quads": int(cells(keep).sum()),
                "cm2": cm2(mesh, keep),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS[23])
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new output directory")
    torch.set_num_threads(2)
    with np.load(args.input) as d:
        m, w = d["mask"], d["width"]
        x = inputs(m, w, np.unpackbits(d["data"], axis=1))
        fit = local_fit(load(args.weights), x, w)
        print("Rays by count (0 to 3)", np.bincount(fit[0].argmax(1), minlength=4))
        entries = export(args.out, args.out.name, m, d["origin"], d["direction"], *fit)
    if not entries:
        print("No patch passed the screen")
    for entry in entries:
        print(
            entry["file"], entry["vertices"], "vertices", round(entry["cm2"], 3), "cm^2"
        )


if __name__ == "__main__":
    main()
