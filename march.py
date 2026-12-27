"""Advance a mesh edge through the CT volume without an opposite bank."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

STEP = 4
DIST = STEP * 2.0
MODEL = Path(__file__).with_name("edge.npz")
X = np.arange(-8, 15, 2, dtype=np.float32)
Z = np.arange(-9, 10, dtype=np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def profiles(scan, p, u, v):
    """CT section along the growth direction, pooled across the edge."""
    if hasattr(scan, "groups"):
        out = np.empty((len(p), len(X), len(Z)), np.float32)
        for rows, window, xyz in scan.groups(p):
            for begin in range(0, len(rows), 2048):
                part = slice(begin, begin + 2048)
                ix = rows[part]
                out[ix] = profiles(window, xyz[part], u[ix], v[ix])
        return out
    n = np.cross(u, v)
    if hasattr(scan, "require"):
        # X spans [-8, 14]. Include the neighbour used by trilinear interpolation.
        middle = p + 3 * u
        radius = 11 * np.abs(u) + 4 * np.abs(v) + 9 * np.abs(n) + 0.001
        lo = np.floor(middle - radius).astype(int)
        hi = np.floor(middle + radius).astype(int) + 1
        scan = scan.require(lo, hi)
    line = p[:, None, :] + X[:, None] * u[:, None, :]
    plane = line[:, :, None] + Z[:, None] * n[:, None, None]
    a = np.zeros(plane.shape[:-1], np.float32)
    for d in (-4, -2, 0, 2, 4):
        coords = (plane + d * v[:, None, None]).transpose(3, 0, 1, 2)[::-1]
        a += map_coordinates(scan, coords, order=1, mode="nearest", output=np.float32)
    a *= 0.2
    return a


def normalise(a):
    x = a.reshape(len(a), -1)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 4)


def network(weights, a):
    x = normalise(a)
    for w, b in weights[:-1]:
        x = np.maximum(x @ w + b, 0)
    w, b = weights[-1]
    return x @ w + b


def load(path=MODEL):
    with np.load(path) as d:
        return [(d[f"w{i}"], d[f"b{i}"]) for i in range(len(d.files) // 2)]


def offsets(weights, image):
    """Reverse the normal and subtract to remove dependence on the mesh winding."""
    return (network(weights, image) - network(weights, image[:, :, ::-1])) * 0.5


def smooth(x, width):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def tensor(a):
    """Lucas-Kanade slope of layers crossing the edge."""
    dx, dz = np.gradient(a, 2.0, 1.0, axis=(1, 2))
    weight = np.exp(-0.5 * (((X[:, None] - 4) / 5) ** 2 + (Z / 3) ** 2))
    slope = -(dx * dz * weight).sum((1, 2)) / (10 + (dz**2 * weight).sum((1, 2)))
    return np.arctan(slope)


def grow(scan, seed, steps, weights, method="model", spread=4.0, correction=0.5):
    if (
        seed.shape[0] < 2
        or seed.shape[1] < 6
        or not np.isfinite(seed).all()
        or steps < 1
    ):
        raise ValueError("Each new strip needs a valid edge with six columns or more")
    if method not in ("straight", "tensor", "model"):
        raise ValueError("Unknown growth method")
    p = seed[:, -1].copy()
    u = unit(smooth(p - seed[:, -6], 2.5))
    axis = np.arange(1, STEP + 1, dtype=np.float32)[None, :, None] * 2
    if method == "straight":
        return (
            p[:, None]
            + u[:, None] * np.arange(2, 2 * steps + 1, 2, dtype=np.float32)[:, None]
        )
    out = []
    for _ in range(0, steps, STEP):
        tangent = smooth(np.gradient(p, axis=0), 2.5)
        n = unit(np.cross(u, tangent))
        v = np.cross(n, u)
        a = profiles(scan, p, u, v)
        if method == "tensor":
            theta = tensor(a) * 1.1
        else:
            prediction = offsets(weights, a)
            offset = prediction[:, 2] - (1 - correction) * prediction[:, 0]
            theta = np.arcsin(np.clip(offset / DIST, -0.65, 0.65))
        direction = u * np.cos(theta[:, None]) + n * np.sin(theta[:, None])
        direction = unit(smooth(direction, spread))
        step = p[:, None] + axis * direction[:, None]
        p = step[:, -1]
        u = direction
        out.append(step)
    return np.concatenate(out, axis=1)[:, :steps]
