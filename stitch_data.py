"""Resample a section of a registered surface and probe its M7 normal profiles."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from radial import decode
from turn_test import reference

BOUNDS = {44: 140, 45: 140, 46: 140, 47: 16, 48: 16, 49: 24}
Z = np.arange(-44, 101, dtype="f4")
BASE = 24
STOP = 68
LAST = 212
STEP = 4


def subdivide(g, step):
    """Split the two triangles of each quad along its NW to SE diagonal."""
    if (
        step < 1
        or min(g.shape[:2]) < 2
        or g.shape[-1] != 3
        or not np.isfinite(g).all()
        or (g <= 0).any()
    ):
        raise ValueError("A finite, complete source rectangle is required")
    y, x = np.mgrid[: (len(g) - 1) * step + 1, : (g.shape[1] - 1) * step + 1]
    i = (y // step).clip(max=len(g) - 2)
    j = (x // step).clip(max=g.shape[1] - 2)
    u = (y / step - i)[..., None].astype("f4")
    v = (x / step - j)[..., None].astype("f4")
    return (
        g[i, j] * (1 - np.maximum(u, v))
        + g[i + 1, j + 1] * np.minimum(u, v)
        + g[i + 1, j] * np.maximum(u - v, 0)
        + g[i, j + 1] * np.maximum(v - u, 0)
    )


def normals(a):
    b = gaussian_filter(a, (STEP * 1.25, STEP * 1.25, 0))
    n = np.cross(np.gradient(b, axis=1), np.gradient(b, axis=0))
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    if np.min(norm) < 1.0e-6:
        raise ValueError("Degenerate source rectangle")
    return n / norm


def frame(root, i):
    g = reference(root, f"0139_w{i:03}")
    a = subdivide(g[BASE : STOP + 1, BOUNDS[i] : LAST + 1], STEP)
    return a, normals(a)


read = lru_cache(maxsize=15)(decode)


def gather(root, p, n):
    # Tile the mesh so a strip of normals fits in a small dense box.
    out = np.empty((*p.shape[:2], len(Z)), "u1")
    for x in range(0, p.shape[1], 48):
        for y in range(0, p.shape[0], 48):
            key = np.s_[y : y + 48, x : x + 48]
            q = p[key][:, :, None] + n[key][:, :, None] * Z[:, None]
            lo = np.floor(q.min(axis=(0, 1, 2))).astype(int)
            hi = np.ceil(q.max(axis=(0, 1, 2))).astype(int) + 1
            if np.prod(hi - lo) > 128 * 1024**2 or np.any(lo < 0):
                raise ValueError("Check input pixel spacing and volume coordinates")
            box = cutout(root, lo, hi, q)
            map_coordinates(
                box,
                (q.transpose(3, 0, 1, 2)[::-1] - lo[::-1, None, None, None]),
                order=1,
                output=out[key],
                mode="nearest",
            )
    return out


def cutout(source, lo, hi, points):
    if not hasattr(source, "joinpath"):
        if (
            len(source.shape) != 3
            or source.dtype != np.uint8
            or (hi > source.shape[::-1]).any()
        ):
            raise ValueError("Expected a ZYX uint8 volume covering the section")
        return source[tuple(map(slice, lo[::-1], hi[::-1]))]
    # In the sparse benchmark cache only bricks needed by the stencil are present.
    box = np.zeros(tuple((hi - lo)[::-1]), "u1")
    for d in np.ndindex(tuple((hi - 1) // 192 - lo // 192 + 1)):
        cell = lo // 192 + d
        origin = cell * 192
        a = np.maximum(origin, lo)
        b = np.minimum(origin + 192, hi)
        path = source / "_".join(map(str, cell[::-1]))
        if not path.exists():
            if np.any(((points > origin - 1) & (points < origin + 192)).all(axis=-1)):
                raise FileNotFoundError(path)
            continue
        sub = read(path)
        box[tuple(map(slice, (a - lo)[::-1], (b - lo)[::-1]))] = sub[
            tuple(map(slice, (a - origin)[::-1], (b - origin)[::-1]))
        ]
    return box
