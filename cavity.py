"""Reconstruct a small enclosed hole, retaining a map of donor support."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve


def restore(depth, donor, hole):
    """Return two candidate depths in mask order. Leave the input chart intact.

    The first uses only the known boundary. The second pulls towards observed
    values from contact-matched grids and limits each pull near a disagreement.
    Pass only the missing cells of one interior hole as a boolean mask.
    """
    if depth.shape != donor.shape or hole.shape != depth.shape or hole.dtype != bool:
        raise ValueError("Expected a Boolean hole and two aligned grids")
    y, x = np.nonzero(hole)
    if not 1 <= len(y) <= 1024 or np.any(depth[hole] != 0):
        raise ValueError("Select one to 1024 missing cells")
    if (
        (y == 0).any()
        or (x == 0).any()
        or (y >= len(hole) - 1).any()
        or (x >= hole.shape[1] - 1).any()
    ):
        raise ValueError("Open rim")
    labels = np.full(hole.shape, -1, int)
    labels[y, x] = np.arange(len(y))
    rows = y[:, None] + [-1, 0, 1, 0]
    cols = x[:, None] + [0, 1, 0, -1]
    index = labels[rows, cols]
    boundary = depth[rows, cols].astype(float)
    samples = donor[y, x].astype(float)
    if (
        not (np.isfinite(boundary).all() and np.isfinite(samples).all())
        or (samples < 0).any()
    ):
        raise ValueError("Expected finite measurements with zero for missing")
    if (boundary[index < 0] <= 0).any():
        raise ValueError("Incomplete boundary")
    i, j = np.nonzero(index >= 0)
    edges = csr_matrix((np.ones(len(i)), (i, index[i, j])), shape=(len(y), len(y)))
    laplace = diags(np.full(len(y), 4.0)) - edges
    rhs = boundary.sum(1)
    prior = spsolve(laplace, rhs)
    # Strong data term near the continuation of the surrounding sheet.
    # Distant ridges have a bounded influence. No observation means no pull.
    weight = (samples > 0) * 2 / (1 + ((samples - prior) / 6) ** 2)
    estimate = spsolve(laplace + diags(weight), rhs + weight * samples)
    return tuple(np.rint(v * 4) / 4 for v in (prior, estimate))
