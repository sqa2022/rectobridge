"""Read a winding coordinate at a point from nearby tangent planes."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def distances(xyz, normals, turns, points, tree):
    """Pool estimates within a turn. A normal on a distant fold has little weight."""
    groups = tree.query_ball_point(points, 27.0, workers=2)
    row = np.repeat(np.arange(len(points)), [len(g) for g in groups])
    idx = np.fromiter((j for group in groups for j in group), int, count=len(row))
    d = points[row] - xyz[idx]
    h = np.einsum("ij,ij->i", d, normals[idx])
    side = np.einsum("ij,ij->i", d, d) - h * h
    ok = side < 16**2
    row, w, h, side = row[ok], turns[idx[ok]], h[ok], side[ok]
    if not len(row):
        return np.empty((0, 3))
    # One grid interval is about nine working voxels.
    weights = np.exp(-(side + 0.15 * h * h) / 72)
    order = np.lexsort((w, row))
    row, w, h, weights = [x[order] for x in (row, w, h, weights)]
    begin = np.r_[0, np.flatnonzero((np.diff(row) != 0) | (np.diff(w) != 0)) + 1]
    estimate = np.add.reduceat(h * weights, begin) / np.add.reduceat(weights, begin)
    return np.column_stack((row[begin], w[begin], estimate))


def bracket(neighbours):
    selected = []
    for side in (neighbours[:, 2] >= 0, neighbours[:, 2] < 0):
        q = neighbours[side]
        if not len(q):
            return np.empty((0, 5))
        q = q[np.lexsort((abs(q[:, 2]), q[:, 0]))]
        selected.append(q[np.r_[True, np.diff(q[:, 0]) != 0]])
    inside, outside = selected
    i, a, b = np.intersect1d(
        inside[:, 0], outside[:, 0], assume_unique=True, return_indices=True
    )
    return np.column_stack(
        (i, inside[a, 1], outside[b, 1], inside[a, 2], -outside[b, 2])
    )


def read(centre, xyz, normals, turns, points):
    normals = normals.copy()
    axis = np.stack(
        [np.interp(xyz[:, 2], centre[:, 0], centre[:, i]) for i in (1, 2)], 1
    )
    normals[((xyz[:, :2] - axis) * normals[:, :2]).sum(1) < 0] *= -1
    tree = cKDTree(xyz)
    hits = []
    for k in range(0, len(points), 8192):
        rows = distances(xyz, normals, turns, points[k : k + 8192], tree)
        rows[:, 0] += k
        hits.append(rows)
    near = np.vstack(hits)
    return bracket(near), near


def query(scorer, root, centre, points, unit):
    hits = scorer.nodes_tifxyz(f"{root}@2.4", scorer.Near(points), unit)
    if not hits:
        return np.empty((0, 5)), np.empty((0, 3))
    xyz, normal, turns = (np.concatenate(q) for q in zip(*hits))
    return read(centre, xyz, normal, turns, points)


def section(rows, count, unit):
    values = np.full((count, 4), np.nan)
    if len(rows):
        values[rows[:, 0].astype(int)] = rows[:, 1:]
        values[:, 2:] *= unit
    return values


if __name__ == "__main__":
    from spiralrepair import score

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "axis", "xyz", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--unit", type=float, default=8.64)
    args = p.parse_args()
    samples = np.loadtxt(args.xyz, delimiter=",", ndmin=2)
    if samples.shape[1] != 3 or not np.isfinite(samples).all():
        p.error("Expected finite level-zero XYZ triples")
    centre = score.umbilicus(args.axis)[:, [0, 2, 1]] * score.SCAN / args.unit
    rows, _ = query(
        score, args.folder, centre, samples * score.SCAN / args.unit, args.unit
    )
    data = np.column_stack((samples, section(rows, len(samples), args.unit)))
    np.savetxt(
        args.out,
        data,
        fmt="%.10g",
        delimiter=",",
        comments="",
        header="x,y,z,inner,outer,inner_um,outer_um",
    )
