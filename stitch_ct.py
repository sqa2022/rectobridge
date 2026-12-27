"""Check a fitted surface directly on level-zero XY sections of the scan."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from turn_render import section

SLICES = tuple(range(3192, 3900, 64))
WINDOWS = ((4323, 2684, 3644), (4414, 3550, 3568), (3482, 2206, 3649))
LEVEL = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0"


@lru_cache(maxsize=96)
def brick(path):
    return np.fromfile(path, "u1").reshape(-1, 128, 128)


class Raw:
    """A sparse collection of individual CT planes stored in 128-cubed Zarr chunks."""

    def __init__(self, root, full=None):
        self.full = full
        self.files = {}
        for p in root.glob("*-*-*-*-*"):
            z, y, x, a, b = map(int, p.name.split("-"))
            if not 0 <= a < b <= 128 or p.stat().st_size != (b - a) * 16384:
                raise ValueError(f"Truncated CT strip {p}")
            for k in range(a, b):
                self.files[z * 128 + k, y, x] = (p, k - a)

    def tile(self, z, y, x):
        key = (z, y, x)
        if key in self.files:
            p, i = self.files[key]
            return brick(p)[i]
        if self.full:
            p = self.full / f"{z // 128}_{y}_{x}"
            if p.exists():
                return brick(p)[z % 128]
        raise KeyError(key)

    def plane(self, z, lo, hi):
        """Read integer XY rectangle [lo,hi). Unavailable tiles remain NaN."""
        lo = np.asarray(lo, dtype=int)
        hi = np.asarray(hi, dtype=int)
        image = np.full(tuple((hi - lo)[::-1]), np.nan, dtype="f4")
        for y in range(lo[1] // 128, (hi[1] - 1) // 128 + 1):
            for x in range(lo[0] // 128, (hi[0] - 1) // 128 + 1):
                try:
                    patch = self.tile(z, y, x)
                except KeyError:
                    continue
                base = np.array([x, y]) * 128
                left, top = np.maximum(base, lo)
                right, bottom = np.minimum(base + 128, hi)
                image[top - lo[1] : bottom - lo[1], left - lo[0] : right - lo[0]] = (
                    patch[
                        top - base[1] : bottom - base[1],
                        left - base[0] : right - base[0],
                    ]
                )
        return image

    def box(self, center, half):
        center = np.asarray(center, dtype=int)
        lo, hi = center - half, center + half + 1
        volume = np.stack([self.plane(z, lo[:2], hi[:2]) for z in range(lo[2], hi[2])])
        if not np.isfinite(volume).all():
            raise ValueError("Incomplete texture window")
        return volume, lo


def sample_lines(lines):
    """Midpoint quadrature on each segment with at most one voxel per step."""
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    n = np.maximum(1, np.ceil(length).astype(int))
    idx = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(idx)) - (np.cumsum(n) - n)[idx] + 0.5) / n[idx]
    return lines[idx, 0] + delta[idx] * t[:, None], (length / n)[idx]


def exposure(raw, mesh, z):
    lines = section(mesh, z, np.zeros(2))
    if not len(lines):
        return np.zeros(5)
    points, weight = sample_lines(lines)
    lo = np.floor(points.min(0)).astype(int)
    hi = np.ceil(points.max(0)).astype(int) + 2
    image = raw.plane(z, lo, hi)
    v = map_coordinates(image, (points - lo).T[::-1], order=1)
    live = np.isfinite(v)
    return np.array(
        [
            weight.sum(),
            weight[live].sum(),
            *[weight[live & (v < t)].sum() for t in (60, 70, 80)],
        ]
    )
