"""Find adjacent charts from two-sided geometric support in their outer strips."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

from passage_input import faces


def dot(u, v):
    return np.einsum("...i,...i->...", u, v)


def length(v):
    return np.sqrt(dot(v, v))


def unit(v):
    return v / np.maximum(length(v)[..., None], 1e-8)


@dataclass
class Band:
    rc: np.ndarray
    center: np.ndarray
    along: np.ndarray
    down: np.ndarray
    area: np.ndarray
    exposed: np.ndarray
    component: np.ndarray


def band(xyz, area, side, pitch, regions):
    """Keep at most 32 columns inward from each exposed cell."""
    h, w = area.shape
    ok = area > 0
    end = w - 1 - ok[:, ::-1].argmax(1) if side > 0 else ok.argmax(1)
    width = min(32, max(1, w // 3))
    y, k = np.indices((h, width))
    x = end[:, None] - side * k
    x = x.clip(0, w - 1)
    use = ok[y, x] & (x == end[:, None] - side * k)
    y, x, k = y[use], x[use], k[use]
    a, b = xyz[y, x], xyz[y, x + 1]
    c, d = xyz[y + 1, x], xyz[y + 1, x + 1]
    u = ((b - a) + (d - c)) / (2 * pitch)
    v = ((c - a) + (d - b)) / (2 * pitch)
    good = (abs(length(u) - 1) < 0.55) & (abs(length(v) - 1) < 0.55)
    good &= abs(dot(unit(u), unit(v))) < 0.75
    rc = np.column_stack((y, x)).astype(np.int32)
    return Band(
        rc[good],
        ((a + b + c + d) / (4 * pitch))[good],
        u[good],
        v[good],
        area[y, x][good],
        (k == 0)[good],
        regions[y, x][good],
    )


@dataclass
class Boundary:
    name: str
    area: float
    pitch: float
    regions: np.ndarray
    start: Band
    end: Band


def boundary(sheet):
    a = faces(sheet.xyz, sheet.pitch)
    ids, _ = label(a > 0)
    sizes = np.bincount(ids.ravel(), weights=a.ravel())
    return Boundary(
        sheet.name,
        float(a.sum(dtype=float)),
        sheet.pitch,
        sizes,
        *(band(sheet.xyz, a, side, sheet.pitch, ids) for side in (-1, 1)),
    )


def projection(points, along, down, target, indices):
    """Distance and overhang relative to a local parametric cell, in grid steps."""
    u, v = target.along[indices], target.down[indices]
    n = np.cross(u, v)
    size = np.maximum(length(n), 1e-6)
    n /= size[..., None]
    p = points - target.center[indices]
    x = dot(np.cross(p, v), n) / size
    y = dot(np.cross(u, p), n) / size
    beyond = np.hypot(np.maximum(0, abs(x) - 0.5), np.maximum(0, abs(y) - 0.5))
    cosine = dot(n, unit(np.cross(along, down)))
    compatible = (cosine > 0.85) & (dot(unit(u), unit(along)) > 0.65)
    return np.where(compatible, abs(dot(p, n)), np.inf), beyond


def contacts(src, other, side, tree):
    """Land the outer edge of one chart in the other chart's strip."""
    edge = np.flatnonzero(src.exposed)
    if not len(edge) or not len(other.rc):
        return np.empty((0, 4), np.int32)
    u, v = src.along[edge], src.down[edge]
    p = src.center[edge] + 0.5 * side * u
    dist, idx = tree.query(p, k=4, distance_upper_bound=1.3)
    idx = idx.clip(max=len(other.rc) - 1)
    height, overlap = projection(p[:, None], u[:, None], v[:, None], other, idx)
    cost = np.where(dist < 1.3, height + overlap, np.inf)
    j = cost.argmin(1)
    i = np.flatnonzero(cost[np.arange(len(p)), j] < 0.18)
    return np.column_stack((src.rc[edge[i]], other.rc[idx[i, j[i]]]))


def prospects(sides, side):
    """Find likely neighbours by proximity alone, without turn identifiers."""
    offset = [s.start if side > 0 else s.end for s in sides]
    points = np.concatenate([edge.center[::3] for edge in offset])
    owner = np.repeat(np.arange(len(sides)), [len(edge.center[::3]) for edge in offset])
    if not len(points):
        return
    tree = cKDTree(points)
    for i, s in enumerate(sides):
        a = s.end if side > 0 else s.start
        dist, ix = tree.query(a.center[a.exposed][::2], k=12, distance_upper_bound=2.5)
        counts = np.bincount(owner[ix[dist < 2.5]], minlength=len(sides))
        counts[i] = 0
        for j in np.argsort(-counts)[:5]:
            if counts[j] >= 4:
                yield (i, int(j)) if side > 0 else (int(j), i)


def candidates(sides):
    @lru_cache(maxsize=12)
    def index(i, start):
        strip = sides[i].start if start else sides[i].end
        return cKDTree(strip.center)

    for i, j in sorted(set(prospects(sides, 1)) | set(prospects(sides, -1))):
        a, b = sides[i].end, sides[j].start
        fwd = contacts(a, b, 1, index(j, True))
        rev = contacts(b, a, -1, index(i, False))
        if min(len(fwd), len(rev)):
            yield i, j, fwd, rev[:, [2, 3, 0, 1]]
