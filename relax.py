"""Reconcile CT evidence on horizontal and vertical edges of a grown patch."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from march import STEP, offsets, profiles, unit


def links(shape):
    ids = np.arange(np.prod(shape)).reshape(shape)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    i = np.arange(len(a))
    one = np.ones(len(a))
    matrix = coo_matrix(
        (np.r_[-one, one], (np.r_[i, i], np.r_[a, b])), shape=(len(i), ids.size)
    )
    return a, b, matrix.tocsr()


def observe(scan, mesh, weights, a, b):
    """Read the same chord from each endpoint with a shared normal direction."""
    dy, dx = np.gradient(mesh, axis=(0, 1))
    normals = unit(np.cross(dx, dy)).reshape(-1, 3)
    xyz = mesh.reshape(-1, 3)
    u = unit(xyz[b] - xyz[a])
    v = unit(np.cross(normals[a] + normals[b], u))

    def estimate(points, u, v):
        x = profiles(scan, points, u, v)
        return offsets(weights, x)

    left = estimate(xyz[a], u, v)
    right = estimate(xyz[b], -u, -v)
    return (left + right[:, ::-1]) * 0.5, normals


def settle(scan, mesh, weights, fixed, passes=2, screen=0.15, damping=0.90):
    """Solve for the signed correction at every fourth node and prolong to full resolution."""
    if any((n - 1) % STEP for n in mesh.shape[:2]):
        raise ValueError("Use a grid of 4k+1 nodes per side")
    coarse = mesh[::STEP, ::STEP].copy()
    a, b, grad = links(coarse.shape[:2])
    count = np.bincount(np.r_[a, b])
    anchor = fixed[::STEP, ::STEP].ravel()
    system = (grad.T @ grad + diags(screen * count))[~anchor][:, ~anchor].tocsc()
    for _ in range(passes):
        d, n = observe(scan, coarse, weights, a, b)
        unary = np.bincount(a, d[:, 0], minlength=len(count)) + np.bincount(b, d[:, 2])
        target = grad.T @ (d[:, 2] - d[:, 0]) + screen * unary
        correction = np.zeros(len(count))
        correction[~anchor] = spsolve(system, target[~anchor])
        coarse += (damping * np.clip(correction[:, None], -2, 2) * n).reshape(
            coarse.shape
        )
    delta = coarse - mesh[::STEP, ::STEP]
    indices = np.indices(mesh.shape[:2], dtype=np.float32) / STEP
    result = mesh.copy()
    for i in range(3):
        result[:, :, i] += map_coordinates(
            delta[:, :, i], indices, order=3, mode="nearest"
        )
    result[fixed] = mesh[fixed]
    return result
