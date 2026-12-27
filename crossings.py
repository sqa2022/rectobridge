"""Measure the first intersection of a normal segment with a registered winding."""

import numpy as np
from scipy.spatial import cKDTree


def triangles(g):
    """Triangulate fully present cells and omit edges spanning a tear."""
    valid = g[..., 2] > 0
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = [x[ok] for x in (g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:])]
    # Two native pitches on the sides, two diagonals across a cell.
    intact = np.linalg.norm(a - c, axis=1) <= 58
    for p, q in ((a, b), (b, c), (c, d), (d, a)):
        intact &= np.linalg.norm(p - q, axis=1) <= 41
    return np.concatenate(
        [np.stack((a[intact], m[intact], c[intact]), 1) for m in (b, d)]
    ).astype("f8")


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def hit(x, v, tri):
    """Möller–Trumbore intersection, accepting either triangle orientation."""
    a, b, c = tri.transpose(1, 0, 2)
    u, w = b - a, c - a
    r = x - a
    h = np.cross(v, w)
    k = np.cross(r, u)
    det = dot(u, h)
    ok = np.abs(det) > 1e-9
    det[~ok] = 1
    s, t = dot(r, h) / det, dot(v, k) / det
    d = dot(w, k) / det
    good = ok & (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8) & (d > 0)
    return np.where(good, d, np.inf)


def depth(p, n, target, limit=45):
    """Check all candidate triangles. Infinite distance means no hit in range."""
    tri = triangles(target)
    best = np.full(len(p), np.inf)
    if not len(tri) or not len(p):
        return best
    centres = tri.mean(1)
    radii = np.linalg.norm(tri - centres[:, None], axis=2).max(1)
    tree = cKDTree(centres)
    v = n.astype("f8")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    mid = p + (limit / 2) * v
    # If a segment and triangle intersect, their enclosing balls must overlap.
    for start in range(0, len(p), 8192):
        block = cKDTree(mid[start : start + 8192])
        pairs = block.sparse_distance_matrix(
            tree, limit / 2 + radii.max(), output_type="ndarray"
        )
        take = pairs["v"] <= limit / 2 + radii[pairs["j"]]
        i, j = pairs["i"][take] + start, pairs["j"][take]
        dist = hit(p[i], v[i], tri[j])
        np.minimum.at(best, i, dist)
    best[best > limit] = np.inf
    return best
