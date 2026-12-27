"""Continue a sheet from one end of a section across a known single-layer slip."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from repair import read_mesh, write_mesh
from stitch_data import STEP, Z, gather, normals, subdivide


class Chains:
    def __init__(self, path):
        self.library = ct.CDLL(str(Path(path).resolve(strict=True)))
        self.library.marginal.argtypes = (
            [ct.c_void_p] * 2 + [ct.c_int] * 4 + [ct.c_float] * 2
        )
        self.library.marginal.restype = ct.c_int

    def sweep(self, cost, axis, weight):
        x = np.ascontiguousarray(cost, "f4")
        if x.ndim != 3 or not np.isfinite(x).all() or not np.isfinite(weight):
            raise ValueError("Expected finite costs and weight")
        out = np.empty_like(x)
        if not self.library.marginal(
            x.ctypes.data, out.ctypes.data, *x.shape, axis, weight, 14.0
        ):
            raise ValueError("Invalid sweep parameters or allocation failure")
        return out


def energy(profiles, shift=True):
    """The top edge takes the next ridge. The bottom edge stays near its source."""
    signal = gaussian_filter(profiles.astype("f4") / 255, (0.45, 0.45, 1.4))
    cost = 1 - np.minimum(signal * 1.65, 1)
    cost += 0.0015 * np.abs(Z) + 0.012 * np.maximum(-Z - 12, 0)
    pin = 0.004 * np.minimum(Z**2, 1600)
    cost[-10:] += pin
    if shift:
        cost[:10] += 0.012 * np.maximum(10 - Z, 0) ** 2 + 0.002 * np.abs(Z - 21)
    else:
        cost[:10] += pin
    return cost


def relax(d):
    """Spread the excess of a sharp offset step over its neighbours."""
    d = gaussian_filter(d, 1.4)
    for _ in range(36):
        delta = np.zeros_like(d)
        for x, f in ((d, delta), (d.T, delta.T)):
            inc = np.diff(x, axis=0)
            flux = 0.23 * (inc - np.clip(inc, -2.6, 2.6))
            f[1:] -= flux
            f[:-1] += flux
        d += delta
    return d


def trace(chains, profiles, shift=True):
    if (
        profiles.ndim != 3
        or profiles.shape[2] != len(Z)
        or profiles.dtype != np.uint8
        or min(profiles.shape[:2]) < 20
    ):
        raise ValueError("Expected a dense grid of M7 byte profiles")
    # Path costs along the slip direction become evidence for adjacent paths.
    vertical = chains.sweep(energy(profiles, shift), 0, 0.035)
    cross = chains.sweep(vertical, 1, 0.22)
    mass = np.exp(-cross / 0.8)
    return relax((mass * Z).sum(2) / mass.sum(2))


def orientation(q, n):
    """Signed projected areas of both triangles at every complete cell."""
    a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, :-1], q[1:, 1:]
    return np.minimum(
        (np.cross(b - a, d - a) * n[:-1, :-1]).sum(-1),
        (np.cross(d - a, c - a) * n[:-1, :-1]).sum(-1),
    )


def repair(chains, volume, mesh, box, side):
    if side not in (-1, 1):
        raise ValueError("Choose a side, +1 or -1")
    y, x, h, w = box
    if (
        min(y, x) < 0
        or h - y < 5
        or w - x < 5
        or h >= len(mesh)
        or w >= mesh.shape[1]
        or (h - y) * (w - x) > 20000
    ):
        raise ValueError(
            "Choose an interior span of 5 or more cells on each axis, up to 20000 cells"
        )
    a = subdivide(mesh[y : h + 1, x : w + 1], STEP)
    n = normals(a) * side
    profile = gather(volume, a, n)
    q = a + n * trace(chains, profile)[..., None]
    if (orientation(q, n * side) <= 0).any():
        raise ValueError("Fold in the proposed sheet. Choose a smaller section")
    return q


def main():
    import zarr

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("zarr", type=Path, help="M7 level 0 array")
    p.add_argument("mesh", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--box",
        nargs=4,
        type=int,
        required=True,
        metavar=("ROW0", "COL0", "ROW1", "COL1"),
    )
    p.add_argument("--side", type=int, choices=(-1, 1), default=1)
    args = p.parse_args()
    grid, meta = read_mesh(args.mesh, native=False)
    if not np.allclose(meta["scale"], [1 / 20.5] * 2, rtol=0.05):
        raise ValueError("Expected a source pitch close to 20.5 voxels")
    v = zarr.open_array(str(args.zarr), mode="r")
    q = repair(Chains(args.library), v, grid, args.box, args.side)
    write_mesh(args.output, q, meta, scale=float(meta["scale"][0]) * STEP)


if __name__ == "__main__":
    main()
