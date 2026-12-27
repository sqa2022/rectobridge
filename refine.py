"""Place a curve on a CT ridge by matching normal profiles from its two banks."""

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.special import softmax

from bridge import CONTEXT, OFFSETS, banks, frame
from geometry import predict


def evidence(image, radius=6):
    """Normalized photometric correlation to left and right cross sections."""
    width = image.shape[1] - 2 * CONTEXT
    sm = gaussian_filter(image.astype(np.float32), (1.65, 1.25, 0.65))
    x = np.lib.stride_tricks.sliding_window_view(sm, 2 * radius + 1, axis=2)
    x = x - np.mean(x, axis=-1, keepdims=True)
    x /= np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1)
    centre = len(OFFSETS) // 2 - radius

    def template(values):
        local = gaussian_filter1d(values[:, :, centre].mean(axis=1), 4, axis=0)
        return 0.6 * local + 0.4 * local.mean(axis=0)

    a = template(x[:, : CONTEXT - 1])
    b = template(x[:, -CONTEXT + 1 :])
    t = np.arange(1, width + 1, dtype=np.float32)[None, :, None] / (width + 1)
    ref = a[:, None, :] * (1 - t) + b[:, None, :] * t
    v = x[:, CONTEXT:-CONTEXT]
    return np.einsum("hwk,hwzk->hwz", ref, v), OFFSETS[radius:-radius]


def follow(corr, levels, mean, strength=4, spread=4.5, step=0.5):
    """Marginalize over continuous-looking paths with anchored endpoints."""
    width = mean.shape[1]
    t = np.linspace(0, 1, width + 2, dtype=np.float32)[1:-1, None]
    sig = 0.4 + spread * 4 * t * (1 - t)
    diff = levels - mean[:, :, None]
    score = strength * corr - 0.5 * (diff / sig) ** 2
    likelihood = softmax(score, axis=-1)
    transition = np.exp(-0.5 * ((levels[None, :] - levels[:, None]) / step) ** 2)

    def message(order):
        m = np.ones_like(likelihood)
        state = np.exp(-0.5 * (levels / step) ** 2)
        for i in order:
            m[:, i, :] = state
            state = (state * likelihood[:, i, :]) @ transition
            state /= np.maximum(state.sum(axis=-1, keepdims=True), 1e-30)
        return m

    forward = message(range(width))
    backward = message(reversed(range(width)))
    posterior = forward * backward * likelihood
    posterior /= np.maximum(posterior.sum(axis=-1, keepdims=True), 1e-30)
    estimate = posterior @ levels
    return gaussian_filter(estimate, (1.15, 0.65))


def integrate(image, target, penalty=0.01):
    """Refine the normal offset using CT flow, with zero shift on both banks.

    The profile is locally transported along the sheet. Fit a velocity on the
    CT corridor by local least squares, then integrate it by solving a pinned
    tridiagonal system per trace. Re-sample velocity along the updated path.
    """
    dx, dz = np.gradient(gaussian_filter(image, (0.9, 0.9, 0.85)), axis=(1, 2))
    blur = (1.7, 1.25, 2.65)
    velocity = -gaussian_filter(dx * dz, blur) / (1 + gaussian_filter(dz * dz, blur))
    h, w = target.shape
    row, col = np.indices((h, w + 1), dtype=np.float32)
    col += CONTEXT - 0.5
    system = np.full((3, w), -1, dtype=np.float32)
    system[1] = 2 + penalty
    path = target
    for _ in range(4):
        pinned = np.pad(path, ((0, 0), (1, 1)))
        mid = (pinned[:, 1:] + pinned[:, :-1]) * 0.5 - OFFSETS[0]
        slope = map_coordinates(velocity, [row, col, mid], order=1, mode="nearest")
        rhs = 1.1 * (slope[:, :-1] - slope[:, 1:]) + penalty * target
        update = solve_banded((1, 1), system, rhs.T).T
        path = 0.2 * path + 0.8 * gaussian_filter(update, (0.6, 0))
    return path


def solve(grid, weights, image, optical=True, **kwargs):
    image = image.astype(np.float32)
    width = weights.shape[1]
    left, right = banks(grid, width)
    prior = predict(left, right, weights)
    _, surface, direction = frame(left, right, width)
    sl = np.s_[:, CONTEXT:-CONTEXT]
    normal = direction[sl]
    displacement = np.sum((prior - surface[sl]) * normal, axis=-1)
    corr, levels = evidence(image)
    offset = follow(corr, levels, displacement, **kwargs)
    if optical:
        offset = integrate(image, offset)
    return prior + (offset - displacement)[..., None] * normal
