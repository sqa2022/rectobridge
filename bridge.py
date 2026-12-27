"""Construct and sample a ruled corridor using only the two banks of a gap."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

CONTEXT = 8
OFFSETS = np.arange(-24, 24, dtype=np.float32)


def banks(grid, width=64):
    if grid.ndim != 3 or grid.shape[-1] != 3 or len(grid) < 2:
        raise ValueError("Expected a grid of shape (rows, columns, 3)")
    extra = grid.shape[1] - width
    if extra < 2 * CONTEXT or extra % 2 or width < 1:
        raise ValueError("Centre the gap with at least eight columns on either side")
    start = extra // 2
    left = grid[:, start - CONTEXT : start]
    right = grid[:, start + width : start + width + CONTEXT]
    for edge in left, right:
        if not np.isfinite(edge).all() or np.any(edge < 0):
            raise ValueError("Missing or invalid anchor coordinates")
    return left, right


def frame(left, right, width):
    """Linear and cubic controls, plus a smoothed unit normal field for CT sampling."""
    a, b = left[:, -1:], right[:, :1]
    span = width + 1
    t = np.arange(1, span, dtype=np.float32)[None, :, None] / span
    linear = a * (1 - t) + b * t
    u = (a - left[:, :1]) / (CONTEXT - 1)
    v = (right[:, -1:] - b) / (CONTEXT - 1)
    cubic = a + (b - a) * t**2 * (3 - 2 * t) + span * t * (1 - t) * ((1 - t) * u - t * v)
    centre = np.concatenate([left, cubic, right], axis=1)
    smooth = gaussian_filter(centre, (1.8, 1.5, 0))
    dv, du = np.gradient(smooth, axis=(0, 1))
    normal = np.cross(du, dv)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length < 1e-5):
        raise ValueError("Degenerate surface tangent")
    return linear, centre, normal / length


def bounds(centre, normal):
    """Inclusive/exclusive level-0 xyz bounds including interpolation support."""
    ends = [centre + d * normal for d in (OFFSETS[0], OFFSETS[-1])]
    low = np.floor(np.min(ends, axis=(0, 1, 2))).astype(int)
    high = np.floor(np.max(ends, axis=(0, 1, 2))).astype(int) + 2
    return low, high


def sample(volume, origin, centre, normal):
    lo, hi = bounds(centre, normal)
    if (lo < origin).any() or (hi > np.asarray(origin) + volume.shape[::-1]).any():
        raise ValueError(f"CT must cover xyz bounding box [{lo}, {hi})")
    xyz = (centre - np.asarray(origin, np.float32))[:, :, None, :] + normal[
        :, :, None, :
    ] * OFFSETS[:, None]
    return map_coordinates(
        volume, xyz[..., ::-1].transpose(3, 0, 1, 2), order=1, output=np.float32
    )
