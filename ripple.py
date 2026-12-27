"""Follow the local phase of repeating papyrus layers in a surface prediction."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt, find_objects
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from front import angles, bend, spread
from march import unit
from prepare import HOST, get
from relax import links
from repair import read_mesh, write_mesh
from tracer import mask

M7 = (
    HOST + "PHerc0139/representations/predictions/surfaces/"
    "20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
)
SIDE = 192


class Surface:
    """A level-zero Zarr v2 byte mask, one compressed file per 192³ chunk."""

    def __init__(self, cache, url=M7):
        self.cache, self.url = Path(cache), url
        self.cache.mkdir(exist_ok=True, parents=True)
        source = self.cache / "origin.txt"
        if source.exists() and source.read_text().strip() != url:
            raise ValueError("Use a separate directory for each surface prediction")
        if not source.exists():
            source.write_text(url)
        spec = self.cache / ".zarray"
        if not spec.exists():
            spec.write_bytes(get(url + "/.zarray"))
        data = json.loads(spec.read_bytes())
        expected = {
            "chunks": [SIDE] * 3,
            "order": "C",
            "dtype": "|u1",
            "fill_value": 0,
            "zarr_format": 2,
            "filters": None,
            "dimension_separator": "/",
        }
        if (
            any(data[key] != value for key, value in expected.items())
            or data["compressor"]["id"] != "blosc"
        ):
            raise ValueError("Unsupported mask layout")
        self.end = np.array(data["shape"][::-1])
        self.block = lru_cache(maxsize=32)(self._read)

    def _read(self, z, y, x):
        from numcodecs import blosc

        path = self.cache / f"{z}_{y}_{x}"
        if path.exists():
            data = path.read_bytes()
        else:
            try:
                data = get(f"{self.url}/{z}/{y}/{x}")
            except FileNotFoundError:
                data = b""
        block = (
            np.frombuffer(blosc.decompress(data), "u1")
            if data
            else np.zeros(SIDE**3, "u1")
        )
        if block.size != SIDE**3:
            raise ValueError(f"Incomplete surface chunk {path.name}")
        if not path.exists():
            path.write_bytes(data)
        return block

    def at(self, points):
        xyz = np.rint(points).astype(np.int32).reshape(-1, 3)
        if not np.isfinite(points).all() or (xyz < 0).any() or (xyz >= self.end).any():
            raise ValueError("Probe outside the mask")
        x, y, z = xyz.T
        nx, ny, _ = (self.end + SIDE - 1) // SIDE
        keys = ((z // SIDE) * int(ny) + y // SIDE) * int(nx) + x // SIDE
        offsets = ((z % SIDE) * SIDE + y % SIDE) * SIDE + x % SIDE
        values = np.empty(len(xyz), np.uint8)
        for key in np.unique(keys):
            zz, rem = divmod(int(key), int(nx * ny))
            yy, xx = divmod(rem, int(nx))
            idx = np.flatnonzero(keys == key)
            values[idx] = self.block(zz, yy, xx)[offsets[idx]]
        return values.reshape(points.shape[:-1]).astype(np.float32) / 255


def harmonic(z, period, width):
    return np.exp(2j * np.pi / period * z - 0.5 * (z / width) ** 2)


def travel(volume, anchor, u, v, distance, period, snap):
    """Integrate two short phase differences instead of choosing a distant peak."""
    normal = np.cross(u, v)
    z = np.arange(-18, 19, 2, dtype="f4")
    lateral = np.array([-3, 0, 3], np.float32)
    along = distance[:, None] * np.array([-0.05, 0.48, 1.01], np.float32)
    lines = (
        anchor[:, None, None]
        + along[:, :, None, None] * u[:, None, None]
        + lateral[:, None] * v[:, None, None]
    )
    profile = volume.at(
        lines[:, :, :, None] + z[:, None] * normal[:, None, None, None]
    ).mean(2)
    c = profile @ harmonic(z, period, 8.5)
    confidence = np.minimum(1, np.abs(c) / 0.95)
    flow = np.angle(c[:, 1:] * c[:, :-1].conj())
    change = (flow * confidence[:, 1:] * confidence[:, :-1]).sum(1)
    dz = (change + snap * np.angle(c[:, 0]) * confidence[:, 0]) * period / (2 * np.pi)

    def shift(height, limit):
        h = np.clip(height, -distance * limit, distance * limit)
        return anchor + np.sqrt(distance**2 - h**2)[:, None] * u + h[:, None] * normal

    # Recenter the step with a narrow window on the predicted winding.
    p = shift(dz, 0.5)
    depth = np.arange(-6, 7, dtype="f4")
    density = sample(volume, p, normal, depth) * np.exp(-0.5 * (depth / 2.7) ** 2)
    return shift(dz + 0.64 * (density @ depth) / np.maximum(0.95, density.sum(1)), 0.55)


def sample(volume, xyz, n, z):
    axis = np.eye(3, dtype="f4")[np.argmin(np.abs(n), axis=1)]
    u = unit(np.cross(n, axis)) * 1.8
    v = np.cross(n, u)
    offsets = np.stack([np.zeros_like(u), u, v, -u, -v], axis=1)
    rays = (xyz[:, None] + offsets)[:, :, None] + z[:, None] * n[:, None, None]
    return volume.at(rays).mean(1)


def unwrap(volume, grid, known, area, period, rounds=2, screen=0.00003):
    """Fit a continuous phase field on mesh edges, clamped to the traced rim."""
    valid = known | area
    free = area.ravel()
    a, b, d = links(valid.shape)
    keep = (free[a] | free[b]) & valid.ravel()[a] & valid.ravel()[b]
    a, b, d = a[keep], b[keep], d[keep][:, free]
    touched = np.unique(np.r_[a, b])
    z = np.arange(-20, 21, dtype="f4")
    kernel = harmonic(z, period, 9)
    phase = np.zeros(valid.size, dtype=np.complex64)
    out = grid.copy()
    xyz = out.reshape(-1, 3)
    for _ in range(rounds):
        n = angles(out, valid)
        for i in range(0, len(touched), 4096):
            idx = touched[i : i + 4096]
            phase[idx] = sample(volume, xyz[idx], n[idx], z) @ kernel
        confidence = np.minimum(1, np.abs(phase) / 2.6)
        flow = np.angle(phase[b] * phase[a].conj()) * period / (2 * np.pi)
        w = (0.04 + confidence[a] * confidence[b]) / (1 + (flow / 3.1) ** 4)
        fit = d.T @ diags(w)
        system = fit @ d + diags(screen * (confidence[free] + 0.02))
        rhs = fit @ flow + screen * confidence[free] * np.angle(
            phase[free]
        ) * period / (2 * np.pi)
        step = spsolve(system.tocsc(), rhs)
        xyz[free] += n[free] * np.clip(step, -7, 7)[:, None] * 0.93
    return out


def follow(volume, grid, known, area, pitch, period=13.0):
    if not 2 <= pitch <= 6 or not 8 <= period <= 20:
        raise ValueError("Use 2–6 voxels per cell and 8–20 voxels between layers")
    if (
        known.shape != grid.shape[:2]
        or area.shape != known.shape
        or known.dtype != bool
        or area.dtype != bool
    ):
        raise ValueError("Provide two boolean masks the size of the mesh")
    if not known.any() or not area.any() or (known & area).any():
        raise ValueError("Need separate approved and target cells")
    if not np.isfinite(grid[known]).all() or (grid[known, 2] <= 0).any():
        raise ValueError("Incomplete approved surface")
    box = find_objects((known | area).astype(np.uint8))[0]
    k, s = known[box], area[box]
    out = np.full_like(grid, -1, dtype=np.float32)
    if binary_fill_holes(k)[s].all() and distance_transform_edt(s).max() * pitch <= 210:
        # Use every bank of a small hole. Farther from the rim, a bending
        # surface can cross many layers before phase correction starts.
        start = bend(grid[box], k)
        out[box] = unwrap(volume, start, k, s, period, rounds=3)
    else:
        start = spread(
            volume, grid[box], k, s, pitch, period, width=1.6, snap=0.28, step=travel
        )
        out[box] = unwrap(volume, start, k, s, period)
    if not np.isfinite(out[area]).all() or (out[area, 2] <= 0).any():
        raise ValueError("Unusable result")
    out[known] = grid[known]
    out[~(known | area)] = -1
    return out


def adjust(volume, grid, known, area, pins, targets, period=13.0):
    """Transport manual edits with a thin plate before solving the phase again."""
    if not pins.any() or (pins & ~area).any() or (area & known).any():
        raise ValueError("Place correction pins inside the target area")
    if (
        targets.shape != (int(pins.sum()), 3)
        or not np.isfinite(targets).all()
        or (targets[:, 2] <= 0).any()
    ):
        raise ValueError("Expected one xyz per pin")
    if (grid[known | area, 2] <= 0).any():
        raise ValueError("Start with a complete prediction")
    # Sample the boundary in row order only for the coarse warp. The
    # subsequent fit constrains every approved cell at full resolution.
    rim = known & (distance_transform_edt(~area) <= 1.5)
    indices = np.argwhere(rim)
    boundary = indices[:: max(1, len(indices) // 96)]
    sites = np.vstack((np.argwhere(pins), boundary))
    delta = np.vstack((targets - grid[pins], np.zeros((len(boundary), 3))))
    out = grid.copy()
    out[pins] = targets
    free = area & ~pins
    if not free.any():
        return out
    if np.linalg.matrix_rank(sites - sites.mean(0)) < 2:
        raise ValueError("Correction sites and boundary must span two dimensions")
    warp = RBFInterpolator(sites, delta, kernel="thin_plate_spline")
    out[free] += warp(np.argwhere(free))
    box = find_objects((known | area).astype(np.uint8))[0]
    out[box] = unwrap(volume, out[box], (known | pins)[box], free[box], period)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sheet", "known", "area", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument("--period", type=float, default=13.0)
    p.add_argument(
        "--pins",
        type=Path,
        help="Refit a complete prediction using a row,col,x,y,z CSV",
    )
    args = p.parse_args()
    g, meta = read_mesh(args.sheet, native=False)
    v = Surface(args.cache)
    known, area = mask(args.known), mask(args.area)
    if args.pins:
        from anchors import read_pins

        sites, xyz = read_pins(args.pins, area)
        q = adjust(v, g, known, area, sites, xyz, args.period)
    else:
        q = follow(v, g, known, area, 1 / meta["scale"][0], args.period)
    write_mesh(args.out, q, meta, scale=meta["scale"][0])


if __name__ == "__main__":
    main()
