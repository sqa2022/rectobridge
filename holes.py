"""Fill enclosed holes in a full sheet, with one sparse solve and no CT download."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from repair import read_mesh, write_mesh

COSTS = Path(__file__).with_name("bending.npy")
OFF = np.indices((3, 3)).reshape(2, 9).T - 1


def components(valid):
    return ndi.label(ndi.binary_fill_holes(valid) & ~valid)


def build_system(missing, support, costs, method="learned"):
    """Keep only rows of the quadratic energy touching an unknown node."""
    h, w = missing.shape
    ids = np.arange(h * w).reshape(h, w)
    yy, xx = np.where(missing)
    idx = np.arange(len(yy))
    rows, cols, values = [], [], []

    def add(mask, columns, weights):
        rows.append(np.repeat(idx[mask], len(weights)))
        cols.append(columns.ravel())
        values.append(np.tile(weights, int(mask.sum())))

    # A small graph tension gives a unique solution at narrow boundaries.
    for dy, dx in OFF[[1, 3, 5, 7]]:
        keep = support[yy + dy, xx + dx]
        a, b = yy[keep], xx[keep]
        tension = 1 if method == "harmonic" else 0.001
        add(keep, np.column_stack([ids[a, b], ids[a + dy, b + dx]]), [tension, -tension])
    if method == "biharmonic":
        lap = np.array([0, 1, 0, 1, -4, 1, 0, 1, 0])
        costs = [np.outer(lap, lap)]
    if method != "harmonic":
        # A stencil may span an interior hole, never the outside of the sheet.
        active = ndi.minimum_filter(support, size=3, mode="constant", cval=0)
        dy, dx = OFF.T
        for j in range(9):
            a, b = yy - dy[j], xx - dx[j]
            keep = active[a, b]
            if keep.any():
                vertices = ids[a[keep, None] + dy, b[keep, None] + dx]
                add(keep, vertices, costs[0][j])
    matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(yy), h * w),
    ).tocsr()
    matrix.eliminate_zeros()
    lhs = matrix[:, missing.ravel()].tocsc()
    rhs = matrix[:, ~missing.ravel()]
    keep = np.unique(rhs.indices)
    return splu(lhs), rhs[:, keep], ids[~missing][keep]


def apply(system, grids):
    solver, rhs, keep = system
    points = grids.reshape(len(grids), -1, 3)[:, keep].transpose(1, 0, 2).reshape(len(keep), -1)
    origin = points.mean(axis=0, dtype=float)
    values = solver.solve(-(rhs @ (points - origin))) + origin
    return values.reshape(-1, len(grids), 3).transpose(1, 0, 2).astype(np.float32)


def proposals(grid, costs, max_nodes=2048):
    valid = grid[..., 2] > 0
    labels, n = components(valid)
    sizes = np.bincount(labels.ravel())
    ok = sizes <= max_nodes
    ok[0] = False
    fill = ok[labels]
    result = grid.copy()
    if fill.any():
        system = build_system(fill, valid | fill, costs)
        result[fill] = apply(system, grid[None])[0]
        # Reject a component as a unit if any of its incident edges collapses
        # or stretches excessively. A rejected value is never an anchor.
        bad = ~np.isfinite(result).all(axis=-1) | (result.min(axis=-1) < 0) | (result[..., 2] <= 0)
        for axis in (0, 1):
            lengths = np.linalg.norm(np.diff(result, axis=axis), axis=-1)
            edge = (lengths < 0.8) | (lengths > 3.2)
            left = np.moveaxis(bad, axis, 0)
            left[:-1] |= np.moveaxis(edge, axis, 0)
            left[1:] |= np.moveaxis(edge, axis, 0)
        # Both triangles of every affected quad must face the same way.
        p, q, r, s = result[:-1, :-1], result[:-1, 1:], result[1:, 1:], result[1:, :-1]
        u = np.cross(q - p, s - p)
        v = np.cross(s - r, q - r)
        folded = (u * v).sum(axis=-1) <= 0
        surface = valid | fill
        folded &= surface[:-1, :-1] & surface[1:, :-1] & surface[:-1, 1:] & surface[1:, 1:]
        for dy in (0, 1):
            for dx in (0, 1):
                bad[dy : dy + folded.shape[0], dx : dx + folded.shape[1]] |= folded
        ok[labels[bad & fill]] = False
        result[~ok[labels]] = grid[~ok[labels]]
    info = {
        "holes": int(n),
        "proposed": int(ok.sum()),
        "missing": int(sizes[1:].sum()),
        "added": int(sizes[ok].sum()),
    }
    return result, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", action="store_true", help="Process each child TIFXYZ directory")
    p.add_argument("--max-nodes", type=int, default=2048)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    jobs = [(a.input, a.output)]
    if a.batch:
        jobs = [
            (d, a.output / d.name) for d in sorted(a.input.iterdir()) if (d / "x.tif").is_file()
        ]
        if not jobs:
            p.error("No TIFXYZ directories found")
    costs = np.load(COSTS)
    for source, target in jobs:
        xyz, meta = read_mesh(source)
        repaired, report = proposals(xyz, costs, a.max_nodes)
        write_mesh(target, repaired, meta)
        print(source.name, json.dumps(report))


if __name__ == "__main__":
    main()
