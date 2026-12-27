"""Fit a coordinate-equivariant interpolation rule from complete surfaces."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from bridge import CONTEXT


def baseline(left, right, width):
    """Controls: chord, measured endpoint slopes, clamped cubic."""
    t = np.arange(1, width + 1, dtype=np.float32)[None, :, None] / (width + 1)
    a, b = left[:, -1:], right[:, :1]
    line = a + (b - a) * t
    u = (a - left[:, :1]) / (CONTEXT - 1)
    v = (right[:, -1:] - b) / (CONTEXT - 1)
    cubic = a + (b - a) * t**2 * (3 - 2 * t) + (width + 1) * t * (1 - t) * ((1 - t) * u - t * v)
    return line, cubic


def features(left, right, width):
    """Deviations of the two visible banks from the chord, at four transverse scales."""
    a, b = left[:, -1:], right[:, :1]
    k = np.arange(1, CONTEXT, dtype=np.float32)[None, :, None]
    delta = (b - a) / (width + 1)
    left_residual = left[:, -2::-1] - a + k * delta
    right_residual = right[:, 1:] - b - k * delta
    base = np.concatenate([left_residual, right_residual], axis=1)
    parts = [base]
    for sigma in (2, 6, 16):
        smooth = gaussian_filter1d(base, sigma, axis=0, mode="nearest")
        parts.append(smooth)
    return np.concatenate(parts, axis=1).transpose(0, 2, 1)


def mirror(x):
    return x.reshape(*x.shape[:-1], -1, 2, CONTEXT - 1)[..., ::-1, :].reshape(x.shape)


def predict(left, right, weights):
    line, _ = baseline(left, right, weights.shape[1])
    error = features(left, right, weights.shape[1]) @ weights
    return line + error.transpose(0, 2, 1)


class Moments:
    def __init__(self):
        n = (CONTEXT - 1) * 2 * 4
        self.xx = np.zeros((n, n))
        self.xy = None
        self.count = 0

    def update(self, left, right, hidden):
        width = hidden.shape[1]
        chord, _ = baseline(left, right, width)
        x = features(left, right, width).reshape(-1, self.xx.shape[0]).astype(float)
        y = (hidden - chord).transpose(0, 2, 1).reshape(-1, width).astype(float)
        self.xx += x.T @ x
        if self.xy is None:
            self.xy = np.zeros((x.shape[1], width))
        self.xy += x.T @ y
        self.count += len(left)

    def solve(self, ridge=0.002):
        xx = (self.xx + mirror(mirror(self.xx).T).T) / 2
        xy = (self.xy + mirror(self.xy.T).T[:, ::-1]) / 2
        return np.linalg.solve(xx + np.eye(len(xx)) * ridge * self.count, xy).astype(np.float32)
