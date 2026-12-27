"""Fit a complete winding to a sparse control grid and a level-0 surface mask."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from front import angles
from march import unit
from relax import links
from repair import read_mesh, write_mesh
from ripple import Surface, harmonic

SCALE = 0.048780741975823265  # native PHerc0139 w056–w059 t2 grids


def interpolate(values, valid, step):
    """Cubic interpolation down each contiguous run. Use one-sided end tangents."""
    h = np.arange(len(values)) * step
    prev = np.zeros_like(valid)
    after = np.zeros_like(valid)
    prev[1:] = valid[:-1]
    after[:-1] = valid[1:]
    val = (values - np.roll(values, 1, axis=0)) * prev[..., None]
    val += (np.roll(values, -1, axis=0) - values) * after[..., None]
    grad = val / np.maximum(prev.astype(int) + after, 1)[..., None]
    spline = CubicHermiteSpline(h, values, grad / step, axis=0)
    y = np.arange(h[-1] + 1)
    covered = valid[y // step] & valid[(y + step - 1) // step]
    out = spline(y).astype("f4")
    out[~covered] = -1
    return out, covered


def initialize(pins, step):
    """Average both interpolation orders, retaining the holes in the lattice."""
    valid = pins[..., 2] > 0
    if min(valid.shape) < 2 or not valid.any() or step < 2 or step > 32:
        raise ValueError("Provide a lattice of points with a stride between 2 and 32")
    if not np.isfinite(pins).all():
        raise ValueError("Use -1 for absent control points")

    def both(p, k):
        rows, ok = interpolate(p, k, step)
        cols, ok = interpolate(rows.transpose(1, 0, 2), ok.T, step)
        return cols.transpose(1, 0, 2), ok.T

    first, ok = both(pins, valid)
    second, _ = both(pins.transpose(1, 0, 2), valid.T)
    grid = 0.5 * (first + second.transpose(1, 0, 2))
    fixed = np.zeros_like(ok)
    fixed[::step, ::step] = valid
    grid[fixed] = pins[valid]
    return grid, ok, fixed


def chords(vol, xyz, n, a, b):
    """Resolve a native 20.5-voxel edge with four shorter phase differences."""
    z = np.arange(-20, 21, 2, dtype="f4")
    kernel = harmonic(z, 13, 9)
    diff = xyz[b] - xyz[a]
    t = np.linspace(0, 1, 5, dtype="f4")[None, :, None]
    normals = unit(n[a, None] * (1 - t) + n[b, None] * t).reshape(-1, 3)
    p = (xyz[a, None] + t * diff[:, None]).reshape(-1, 3)
    across = unit(np.cross(np.repeat(diff, 5, axis=0), normals))
    line = p[:, None] + np.array([-2.4, 0, 2.4], "f4")[:, None] * across[:, None]
    signal = vol.at(line[:, :, None] + z[:, None] * normals[:, None, None]).mean(axis=1)
    c = (signal @ kernel).reshape(len(a), 5)
    mass = np.minimum(1, np.abs(c) / 1.45)
    delta = np.angle(c[:, 1:] * c[:, :-1].conj()) * 13 / (2 * np.pi)
    height = (delta * np.minimum(1, 2 * mass[:, 1:] * mass[:, :-1])).sum(1)
    confidence = 0.5 * (mass.min(1) + mass.mean(1))
    return height, confidence, c[:, 0], c[:, -1]


def measure(vol, mesh, n, a, b):
    change = np.zeros(len(a), "f4")
    weight = np.zeros(len(a), "f4")
    prior = np.zeros(n.shape[0], "complex64")
    # Visit chords in vertical slabs to reuse decompressed Zarr chunks.
    order = np.argsort(
        mesh[a, 2] // 128 * 10000 + mesh[a, 0] // 128 * 100 + mesh[a, 1] // 128
    )
    for i in range(0, len(a), 1536):
        cur = order[i : i + 1536]
        ia, ib = a[cur], b[cur]
        dz, w, ca, cb = chords(vol, mesh, n, ia, ib)
        change[cur] = dz
        weight[cur] = w
        np.add.at(prior, ia, ca)
        np.add.at(prior, ib, cb)
    return change, weight, prior


def align(volume, seed, valid, fixed, iterations=2):
    """Fit edge heights while penalizing surface curvature. Hold every pin fixed."""
    q = seed.copy()
    mesh = q.reshape(-1, 3)
    a, b, grad = links(valid.shape)
    active = valid.ravel()[a] & valid.ravel()[b]
    a, b, grad = a[active], b[active], grad[active]
    free = (valid & ~fixed).ravel()
    if not free.any():
        return q
    d = grad[:, free]
    curvature = grad.T @ d
    penalty = 0.32 * (curvature.T @ curvature)
    for _ in range(iterations):
        n = angles(q, valid)
        change, weight, prior = measure(volume, mesh, n, a, b)
        conf = np.minimum(1, np.abs(prior[free]) / 6)
        peak = np.angle(prior[free]) * 13 / (2 * np.pi)
        weight = (0.1 + weight**2) / (1 + (change / 9) ** 4)
        fit = d.T @ diags(weight)
        lap = grad.T @ (grad @ mesh)
        target = -np.sum(lap * n, axis=-1)
        system = fit @ d + diags(0.0001 * (0.02 + conf)) + penalty
        rhs = fit @ change + 0.0001 * conf * peak + 0.32 * (curvature.T @ target)
        delta = spsolve(system.tocsc(), rhs)
        mesh[free] += 0.9 * np.clip(delta, -11, 11)[:, None] * n[free]
    if not np.isfinite(mesh[free]).all() or (mesh[free, 2] <= 0).any():
        raise ValueError("Winding fit left the volume")
    return q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "pins", type=Path, help="Coarse TIFXYZ in the PHerc0139 9.362 µm scan"
    )
    p.add_argument("out", type=Path)
    p.add_argument(
        "--step", type=int, default=8, help="Native grid intervals per pin interval"
    )
    p.add_argument("--cache", type=Path, default=Path("m7"))
    args = p.parse_args()
    pins, meta = read_mesh(args.pins, native=False)
    if not np.allclose(meta["scale"], SCALE / args.step, rtol=0.02):
        raise ValueError("Pin spacing must match the requested PHerc0139 lattice")
    base, valid, fixed = initialize(pins, args.step)
    result = align(Surface(args.cache), base, valid, fixed)
    write_mesh(args.out, result, meta, scale=SCALE)


if __name__ == "__main__":
    main()
