"""Flatten a radial strip, save a compact UV map and audit both triangles of every cell."""

import argparse
from pathlib import Path

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

from mates import table
from radial import sheets
from radial_scan import GRID


def tensors(r, grid=GRID):
    """Squared edge lengths and inner product in XYZ on each side of the NW-SE split."""
    a, b, c, d = r[:-1, :-1], r[:-1, 1:], r[1:, :-1], r[1:, 1:]
    valid = (a > 0) & (b > 0) & (c > 0) & (d > 0)
    e = 2 * np.sin(np.pi / grid.angles) ** 2
    for l, h, dy, dr in [(a, b, d - b, b - a + e * a), (c, d, c - a, d - c - e * d)]:
        yield (h - l) ** 2 + 2 * e * l * h, dy * dr, dy**2 + grid.dz**2, valid


def metric(p, s, grid=GRID):
    """Average the symmetric square roots of both triangle metrics per control cell."""
    h, w = p.radius.shape
    ny, nx = (h + s - 2) // s, (w + s - 2) // s
    m = np.zeros((4, ny, nx), "f8")
    for i in range(0, ny, 16):
        r = p.radius[i * s : (i + 16) * s + 1].astype("f") / 8
        for e, f, g, ok in tensors(r, grid):
            det = np.sqrt(np.maximum(0, e * g - f * f))
            scale = np.sqrt(e + g + 2 * det)
            for j, a in enumerate(
                ((e + det) / scale, f / scale, (g + det) / scale, ok)
            ):
                vals = np.where(ok, a, 0.0)
                v = np.add.reduceat(
                    np.add.reduceat(vals, np.arange(0, vals.shape[0], s), axis=0),
                    np.arange(0, vals.shape[1], s),
                    axis=1,
                )
                m[j, i : i + len(v)] += v
    # Fill metric in holes from the nearest region, reducing to the column profile at distance.
    rows = m.sum(1)
    x = np.flatnonzero(rows[3])
    if not len(x):
        raise ValueError("No complete faces")
    pitch = np.interp(np.arange(nx), x, rows[0, x] / rows[3, x])
    base = np.stack(
        np.broadcast_arrays(pitch[None, :], np.zeros((ny, nx)), grid.dz), axis=0
    )
    out = base.copy()
    for sig in (8, 2, 0):
        smooth = gaussian_filter(m, (0, sig, sig)) if sig else m
        np.divide(smooth[:3], smooth[3], out=out, where=smooth[3] > 1e-5)
    return out


def jac(p):
    x = np.diff(p, axis=2)
    y = np.diff(p, axis=1)
    return (x[:, :-1] + x[:, 1:]) * 0.5, (y[:, :, :-1] + y[:, :, 1:]) * 0.5


def solve(target):
    """Fit an integrable gradient with free boundaries using a Neumann Poisson solve."""
    x, y = target
    h, w = x.shape[1:]
    rhs = np.zeros((2, h + 1, w + 1), "f8")

    def add(u, v):
        u[:, 0] = v[:, 0]
        u[:, -1] = v[:, -1]
        u[:, 1:-1] = 0.5 * (v[:, :-1] + v[:, 1:])

    a = np.empty((2, h + 1, w))
    b = np.empty((2, h, w + 1))
    add(a, x)
    add(b.swapaxes(1, 2), y.swapaxes(1, 2))
    rhs[:, :, 1:] += a
    rhs[:, :, :-1] -= a
    rhs[:, 1:] += b
    rhs[:, :-1] -= b

    def eig(n):
        return (2 * np.sin(np.arange(n) * np.pi / (2 * n))) ** 2

    spec = eig(h + 1)[:, None] + eig(w + 1)[None, :]
    spec[0, 0] = 1
    freq = dctn(rhs, type=2, axes=(1, 2), norm="ortho")
    freq[:, 0, 0] = 0
    return idctn(freq / spec, type=2, axes=(1, 2), norm="ortho")


def monotone(p):
    """Minimum symmetric Jacobian eigenvalue over all four corners of every cell."""
    if not np.isfinite(p).all():
        raise ValueError("Non-finite planar coordinates")
    x = np.diff(p, axis=2)
    y = np.diff(p, axis=1)
    val = 1e9
    for u in (x[:, :-1], x[:, 1:]):
        for v in (y[:, :, :-1], y[:, :, 1:]):
            val = min(
                val, np.min((u[0] + v[1] - np.hypot(u[0] - v[1], u[1] + v[0])) * 0.5)
            )
    return float(val)


def fit(m, rounds=12):
    """Align the local metric to each current gradient by a proper rotation, then refit."""
    a, b, c = m
    x, y = np.stack((a, b)), np.stack((b, c))
    p = solve((x, y))
    for _ in range(rounds):
        j, k = jac(p)
        co = a * j[0] + b * (j[1] + k[0]) + c * k[1]
        si = a * j[1] + b * (k[1] - j[0]) - c * k[0]
        norm = np.hypot(co, si)
        co /= norm
        si /= norm
        p = solve(
            (
                np.stack((co * a - si * b, si * a + co * b)),
                np.stack((co * b - si * c, si * b + co * c)),
            )
        )
    return p


def expand(uv, s, row, col):
    """Interpolate the two saved control channels at zero-based sheet addresses."""
    i = np.minimum(row // s, uv.shape[1] - 2)
    j = np.minimum(col // s, uv.shape[2] - 2)
    a = (row - i * s) / s
    b = (col - j * s) / s
    u = uv[:, i, j] * (1 - b) + uv[:, i, j + 1] * b
    v = uv[:, i + 1, j] * (1 - b) + uv[:, i + 1, j + 1] * b
    return u * (1 - a) + v * a


def spectrum(e, f, g, dx, dy):
    norm = e * g - f * f
    jac = dx[0] * dy[1] - dx[1] * dy[0]
    if np.any(jac <= 0) or np.any(norm <= 0):
        raise ValueError("Inverted triangle")
    det = jac / np.sqrt(norm)
    q = (
        np.sum(dx**2, 0) * g + np.sum(dy**2, 0) * e - 2 * np.sum(dx * dy, 0) * f
    ) / norm
    high = np.sqrt(0.5 * q + np.sqrt(np.maximum(0, (0.5 * q) ** 2 - det**2)))
    return np.maximum(high - 1, 1 - det / high)


def distortions(p, uv, s, grid=GRID):
    """Compare true worst-direction length errors with a square lattice of pitch dz."""
    errors = []
    square = []
    for j in range(0, len(p.radius) - 1, 16):
        r = p.radius[j : j + 17].astype(np.float64) / 8
        for i, (e, f, g, ok) in enumerate(tensors(r, grid)):
            y, x = np.nonzero(ok)
            a = expand(uv, s, y + j, x)
            b = expand(uv, s, y + j + i, x + 1 - i)
            d = expand(uv, s, y + j + 1, x + 1)
            dx, dy = (b - a, d - b) if i == 0 else (d - b, b - a)
            metric = e[ok], f[ok], g[ok]
            errors.append(spectrum(*metric, dx, dy).astype("f"))
            step = grid.dz * np.eye(2)[:, :, None]
            square.append(spectrum(*metric, *step).astype("f"))
    return np.concatenate(square), np.concatenate(errors)


def flatten(p, s=8, grid=GRID):
    if s < 1:
        raise ValueError("Bad control step")
    target = metric(p, s, grid)
    controls = fit(target)
    minimum = monotone(controls)
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("The map failed the global monotonicity check")
    uv = (controls - controls.min(axis=(1, 2), keepdims=True)) * s
    return uv, minimum


def summary(errors):
    return {
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "within10": int(np.sum(errors <= 0.10)),
    }


def run(folder):
    rows = []
    s = 8
    for i, (grid, _, p) in enumerate(sheets(folder / "strips.zip", allow_strips=True)):
        if i >= 2:
            break
        if grid != GRID:
            raise ValueError("Expected the native survey")
        uv, margin = flatten(p, s)
        path = folder / f"uv-{i:02}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(
                stream, uv=uv, step=s, shape=p.radius.shape, voxel_um=GRID.voxel_um
            )
        with np.load(path) as saved:
            base, flat = distortions(p, saved["uv"], int(saved["step"]))
        stats = {
            "strip": i,
            "triangles": len(base),
            "min_symmetric": margin,
            **{f"square_{k}": v for k, v in summary(base).items()},
            **summary(flat),
        }
        rows.append(stats)
        print(stats, flush=True)
    table(folder / "flat.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    run(cli.parse_args().folder)
