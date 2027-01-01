"""Fit a displacement map across an unsupported interval of a winding pair."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transfer:
    """A smooth map of display-grid coordinates, in row, column order."""

    pivot: np.ndarray
    radius: float
    coefficients: np.ndarray

    def __call__(self, rc):
        rc = np.asarray(rc, dtype=float)
        return rc + basis(rc - self.pivot, self.radius) @ self.coefficients


def basis(offset, radius):
    # Keep all nonconstant terms in grid units at the nominal half-gap.
    y, x = np.moveaxis(offset, -1, 0)
    u, v = y / radius, x / radius
    return np.stack(
        (
            np.ones_like(x),
            y,
            x,
            y * u,
            y * v,
            x * v,
            y * u * u,
            y * u * v,
            x * u * v,
            x * v * v,
        ),
        axis=-1,
    )


def transfer(anchors, center, pitch, *, mode="balanced"):
    """Predict left-grid coordinates from visible matches on either side.

    Use [right row, right col, left row, left col] in nodes, pitch in mm.
    The evaluation removes every held-out strip before calling this fit.
    """
    a = np.asarray(anchors, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] < 4
        or not np.isfinite(a[:, :4]).all()
        or not np.isfinite(center)
        or not 0 < pitch <= 1.5
    ):
        raise ValueError(
            "Expected finite matches, gap centre and positive grid spacing"
        )
    a = a[np.abs(a[:, 0] - center) * pitch <= 15, :4]
    src = a[:, :2]
    delta = a[:, 2:] - src
    y, x = src.T
    above = y > center
    rows, group, count = np.unique(y, return_inverse=True, return_counts=True)
    if min(above.sum(), (~above).sum()) < 9 or len(rows) < 10:
        raise ValueError("Insufficient rows on either side")

    # Emphasise the closest rows while reducing the leverage of very wide rows.
    dist = np.abs(y - center) * pitch
    dist -= dist.min()
    mass = np.exp(-dist / 0.2)
    if mode != "dense":
        mass /= np.sqrt(count[group])
    lateral = (x - np.average(x, weights=mass)) * pitch
    mass *= np.exp(np.maximum(-50.0, -0.5 * (lateral / 5) ** 2))
    for side in (above, ~above):
        scale = np.sqrt(mass[side].sum())
        if mode == "dense":
            mass[side] *= scale
        else:
            mass[side] /= scale
    mass /= mass.sum()

    radius = 4 / pitch
    pivot = np.array([center, mass @ x])
    terms = basis(src - pivot, radius)
    if mode not in ("balanced", "flexible", "dense"):
        raise ValueError("Unknown weighting rule")
    slope, curvature = (0.1, 0.04) if mode == "flexible" else (0.6, 0.05)
    penalty = np.diag(np.square([0.0, slope, slope] + [curvature * radius] * 7))
    weights = mass
    rounds = 2 if mode == "balanced" else 6
    for i in range(rounds + 1):
        gram = terms.T * weights
        coefficients = np.linalg.solve(gram @ terms + penalty, gram @ delta)
        if i < rounds:
            residual = np.linalg.norm(terms @ coefficients - delta, axis=1)
            cap = max(0.25, 1.3 * np.median(residual[dist < 0.6]))
            weights = mass * np.minimum(1, cap / np.maximum(residual, 0.0001))
            weights /= weights.sum()
    return Transfer(pivot, radius, coefficients)


def predict_intervals(data, pitch, eligible, *, predictor=None):
    """Cross-fit without measuring, filtering or fitting on any hidden match."""
    a = np.asarray(data)
    if not 0 < pitch <= 1.5 or eligible.shape != (len(a),) or eligible.dtype != bool:
        raise ValueError("Expected a boolean scoring mask and valid pitch")
    width = round(8 / pitch)
    bands = (a[:, 0] // width).astype(int)
    prediction = np.full((len(a), 2), np.nan)
    for k in np.unique(bands[eligible]):
        use = (bands == k) & eligible
        visible = bands % 4 != k % 4
        center = width * (k + 0.5) - 0.5
        if predictor is None:
            model = transfer(a[visible, :4], center, pitch)
            prediction[use] = model(a[use, :2])
        else:
            prediction[use] = predictor(a[visible, :4], a[use, :2], center, pitch)
    return prediction
