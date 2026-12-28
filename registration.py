"""Map overlapping two-voxel recto grids into the same row/column frame."""

from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, diags, eye, kron, vstack
from scipy.sparse.linalg import spsolve


def anchor(source, target):
    """Closest rigid motion including a possible reflection of the UV chart."""
    a = source.mean(0)
    b = target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = u @ vt
    return rotation, b - a @ rotation


def supported(x):
    return len(x) >= 300 and np.linalg.eigvalsh(np.cov(x.T))[0] >= 100


def weights(x, shape, step):
    """Each correspondence touches four control points."""
    cell = x / step
    k = np.floor(cell).astype(int)
    fy, fx = (cell - k).T
    val = np.column_stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])
    w = shape[1]
    idx = (k[:, 0] * w + k[:, 1])[:, None] + np.array([0, 1, w, w + 1])
    rows = np.repeat(np.arange(len(x)), 4)
    return coo_matrix(
        (val.ravel(), (rows, idx.ravel())), shape=(len(x), np.prod(shape))
    ).tocsr()


@lru_cache(maxsize=32)
def penalty(shape, tension=0.0001, curvature=0.02):
    """Penalise changes in the local map. Allow a gentle affine trend."""
    h, w = shape

    def delta(n):
        return diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))

    dy = delta(h)
    dx = delta(w)
    slope = vstack([kron(eye(h), dx), kron(dy, eye(w))])
    bend = vstack(
        [
            kron(eye(h), delta(w - 1) @ dx),
            kron(delta(h - 1) @ dy, eye(w)),
            2**0.5 * kron(dy, dx),
        ]
    )
    return (tension * (slope.T @ slope) + curvature * (bend.T @ bend)).tocsc()


class Chart:
    """Transform points from the second grid into the first. No 3D mesh deformation."""

    def __init__(
        self, source, target, shape, step=12, *, tension=0.0001, curvature=0.02
    ):
        self.step = step
        self.shape = np.asarray(shape, int)
        if np.any(self.shape < 3) or np.any((source < 0) | (source > self.shape - 1)):
            raise ValueError("Correspondences outside donor grid")
        self.knots = tuple((self.shape - 1) // self.step + 2)
        self.rotation, self.offset = anchor(source, target)
        matrix = weights(source, self.knots, self.step)
        residual = target - source @ self.rotation - self.offset
        lhs = (matrix.T @ matrix + penalty(self.knots, tension, curvature)).tocsc()
        self.values = spsolve(lhs, matrix.T @ residual)

    def __call__(self, points):
        if np.any((points < 0) | (points > self.shape - 1)):
            raise ValueError("Coordinates outside donor grid")
        correction = weights(points, self.knots, self.step) @ self.values
        return points @ self.rotation + self.offset + correction


class OffsetChart:
    """Average two maps half a cell apart to reduce dependence on knot placement."""

    def __init__(self, source, target, shape):
        settings = {"step": 6, "tension": 0.000005, "curvature": 0.005}
        self.base = Chart(source, target, shape, **settings)
        self.shifted = Chart(source + 3, target, np.asarray(shape) + 3, **settings)
        self.rotation = self.base.rotation

    def __call__(self, points):
        return (self.base(points) + self.shifted(points + 3)) * 0.5
