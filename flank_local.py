"""Add a bounded local correction inside missing strips of a winding map."""

import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from flanks import transfer


def supports(anchors, center, pitch):
    """Average visible matches over 0.9 mm cells on the two shoulders."""
    local = anchors[np.abs(anchors[:, 0] - center) * pitch <= 8]
    if min((local[:, 0] < center).sum(), (local[:, 0] > center).sum()) < 6:
        local = anchors
    a = local[:, :4] * pitch
    index = np.floor((a[:, :2] - [center * pitch, 0]) / 0.9)
    _, group, count = np.unique(index, axis=0, return_inverse=True, return_counts=True)
    avg = np.stack([np.bincount(group, weights=x) / count for x in a.T], axis=1)
    return avg[:, :2], avg[:, 2:] - avg[:, :2], count


def local_map(x, delta, count, queries):
    """A Matérn kernel with affine trend. Coordinates and displacements are in mm."""
    radius = 5.5
    pivot = x.mean(axis=0)
    x = x - pivot

    def kernel(at):
        u = cdist(at, x) / radius
        return (1 + u) * np.exp(-u) + at @ x.T / radius**2 + 4

    covariance = kernel(x)
    covariance.flat[:: len(x) + 1] += 0.02**2 / np.sqrt(count)
    mean = delta.mean(axis=0)
    weight = solve(covariance, delta - mean, assume_a="pos")
    out = np.empty_like(queries)
    for start in range(0, len(queries), 512):
        part = slice(start, start + 512)
        out[part] = queries[part] + mean + kernel(queries[part] - pivot) @ weight
    return out


def predict(visible, queries, center, pitch):
    """Return grid locations. Both fits see the same visible correspondences."""
    a = np.asarray(visible, float)
    a = a[np.abs(a[:, 0] - center) * pitch <= 15, :4]
    return correct(a, queries, center, pitch, transfer(a, center, pitch))


def correct(a, queries, center, pitch, fit):
    """Apply a short-range correction to an existing shoulder fit."""
    base = fit(queries)
    q = np.asarray(queries, float) * pitch
    x, delta, n = supports(a, center, pitch)
    if len(x) > 512:
        return base
    change = local_map(x, delta, n, q) - pitch * base
    distance = cKDTree(a[:, :2] * pitch).query(q)[0]
    size = np.linalg.norm(change, axis=1)
    influence = np.exp(-0.5 * ((size / 0.1) ** 2 + (distance / 4) ** 2))
    return base + change * (influence / pitch)[:, None]
