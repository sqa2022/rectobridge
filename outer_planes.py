"""Anchor a small pair of strips on two native CT sections. No interior CT in the solver."""

import numpy as np
from scipy.ndimage import map_coordinates

from crossing_ct import HALF
from turn_render import section

U = np.arange(-96, 97, dtype=float)
D = np.arange(-5, 6, dtype=float)


def axes(xyz):
    v = np.asarray(xyz[:2], float) - [3050, 3500]
    v /= np.linalg.norm(v)
    return np.array([[v[1], -v[0]], v])


def sample(lines, uv):
    """One hit per parallel ray. Discard ambiguous folds, including self-overlaps."""
    p = (lines - HALF) @ uv.T
    u, v = p.transpose(2, 0, 1)
    if not len(p):
        return np.full(U.shape, np.nan)
    d = u[:, 1] - u[:, 0]
    f = (U - u[:, 0, None]) / np.where(abs(d[:, None]) > 1e-6, d[:, None], np.nan)
    r = np.where(
        (f >= 0) & (f <= 1), v[:, 0, None] + f * (v[:, 1] - v[:, 0])[:, None], np.nan
    )
    hi = np.max(np.where(np.isfinite(r), r, -np.inf), axis=0)
    lo = np.min(np.where(np.isfinite(r), r, np.inf), axis=0)
    return np.where((hi - lo < 0.05) & (abs(hi) < 85), hi, np.nan)


def trajectory(plane, uv, v):
    """Smooth 1D path of small offsets with a robust match to the bright ridge."""
    base = v[:, None] + D[None, :]
    xy = HALF + U[:, None, None] * uv[0] + np.nan_to_num(base)[..., None] * uv[1]
    sample = map_coordinates(plane, xy.transpose(2, 0, 1)[::-1], order=1, cval=0)
    reward = np.clip((sample - 35) / 100, 0, 1) ** 0.75
    cost = 0.013 * D**2 - reward
    cost[~np.isfinite(v)] = np.where(D == 0, 0, np.inf)
    transition = 0.16 * (D[:, None] - D[None, :]) ** 2
    prev = np.zeros(cost.shape, int)
    for i in range(1, len(cost)):
        choices = cost[i - 1, :, None] + transition
        prev[i] = choices.argmin(0)
        cost[i] += choices.min(0)
    state = np.zeros(len(cost), int)
    state[-1] = cost[-1].argmin()
    for i in range(len(cost) - 1, 0, -1):
        state[i - 1] = prev[i, state[i]]
    return D[state]


def grid(mesh, site, depth, uv):
    origin = np.array(site[:2]) - HALF
    return np.stack(
        [
            sample(section(mesh, z, origin), uv)
            for z in range(site[2] - depth, site[2] + depth + 1)
        ]
    )


def frame(surfaces, site, depth):
    """Maximise endpoint geometric support without reading CT. Prefer a radial tie."""
    origin = np.array(site[:2]) - HALF
    cuts = [
        [section(mesh, z, origin) for mesh in surfaces]
        for z in (site[2] - depth, site[2] + depth)
    ]
    best = -1
    for k in range(-9, 9):
        c, s = np.cos(k * np.pi / 18), np.sin(k * np.pi / 18)
        uv = np.array([[c, s], [-s, c]]) @ axes(site)
        hits = np.array([[sample(cut, uv) for cut in end] for end in cuts])
        use = (abs(hits) < 85).all(axis=0) & (U[None, :] ** 2 + hits[0] ** 2 <= 72**2)
        score = use.sum() - 0.01 * abs(k)
        if score > best:
            both = hits[:, 1] - hits[:, 0]
            reverse = np.count_nonzero(both < 0) > np.count_nonzero(both > 0)
            result = -uv if reverse else uv
            best = score
    return result


def refine(v, uv, first, last):
    """Interpolate edge displacements, never the physical surface or a missing value."""
    low = trajectory(first, uv, v[0])
    high = trajectory(last, uv, v[-1])
    return v + np.linspace(low, high, len(v))


def separate(a, b, qa, qb):
    """Never let either sheet move further than 40% of the gap toward its neighbour."""
    gap = b - a
    mask = np.isfinite(gap) & (gap > 0)
    # Leave a pre-existing reversal for review.
    left = np.where(mask, np.minimum(qa, a + 0.4 * gap), qa)
    right = np.where(mask, np.maximum(qb, b - 0.4 * gap), qb)
    reverse = gap <= 0
    return np.where(reverse, a, left), np.where(reverse, b, right)


def points(uv, v):
    return HALF + U[:, None] * uv[0] + v[..., None] * uv[1]


def lines(points):
    valid = np.isfinite(points).all(-1)
    return np.stack([points[:-1], points[1:]], axis=1)[valid[:-1] & valid[1:]]


def matched(image, original, adjusted, rad=72):
    """Same sample indices and original XY circle for both versions."""
    take = np.isfinite(original + adjusted).all(-1) & (
        np.linalg.norm(original - HALF, axis=1) <= rad
    )
    a = map_coordinates(image, original[take].T[::-1], order=1)
    b = map_coordinates(image, adjusted[take].T[::-1], order=1)
    return np.array(
        [len(a), *[int((v < t).sum()) for t in (60, 70, 80) for v in (a, b)]]
    )


def anchored(surfaces, site, depth, first, last):
    """Apply identical blind-to-interior CT adjustments to two types of geometry."""
    for prefix, after in [("T", "C"), ("R", "A"), ("S", "B")]:
        names = sorted(k for k in surfaces if k.startswith(prefix))
        if len(names) != 2:
            raise ValueError("Expected a pair of surfaces")
        uv = frame([surfaces[n] for n in names], site, depth)
        radii = [grid(surfaces[n], site, depth, uv) for n in names]
        moved = separate(*radii, *(refine(r, uv, first, last) for r in radii))
        for name, v, new in zip(names, radii, moved, strict=True):
            yield name, after + name[1:], points(uv, v), points(uv, new)
