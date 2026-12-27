"""Choose between two continuations in a rectified stack of CT sections."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Decision:
    score: float  # positive favours A, negative favours B
    confidence: float  # for sorting, not calibrated
    curves: np.ndarray  # y positions, shape (3, width) in P, A, B order
    votes: np.ndarray


def field(volume, blur, radius):
    """Slope of the less variable direction, regularised in flat regions."""
    smooth = gaussian_filter(volume, (0, blur, blur))
    dy, dx = np.gradient(smooth, axis=(1, 2))
    yy, xy, xx = gaussian_filter(
        np.stack([(a * b).mean(axis=0) for a, b in [(dy, dy), (dx, dy), (dx, dx)]]),
        (0, radius, radius * 1.35),
    )
    gap = np.hypot(yy - xx, 2 * xy)
    floor = max(float(np.median(yy + xx)) * 0.10, 1e-6)
    slope = -2 * xy / np.maximum(gap + yy - xx, floor)
    weight = gap / (xx + yy + floor)
    # Borrow the prevailing direction at a contact or inside a dark gap.
    sigma = radius * 2
    broad = gaussian_filter(slope.clip(-1, 1) * weight, sigma) / np.maximum(
        gaussian_filter(weight, sigma), 1e-5
    )
    alpha = np.minimum(weight * 1.35, 1)
    return alpha * slope.clip(-1.45, 1.45) + (1 - alpha) * broad


def march(slope, anchors):
    """Midpoint integration. A whole family of nearby seeds travels together."""
    h, w = slope.shape
    column = np.rint(anchors[:, 0]).astype(int)
    offsets = np.array([-4, -2, 0, 2, 4])
    seed = anchors[:, 1, None] + offsets
    seed += (column - anchors[:, 0])[:, None] * map_coordinates(
        slope, (anchors[:, 1], anchors[:, 0]), order=1, mode="nearest"
    )[:, None]
    y = np.empty((*seed.shape, w), dtype="f8")

    # Start each stream as the sweep reaches its own seed column.
    def sample(x, v):
        v = np.clip(v, 0, h - 1.001)
        i = v.astype(int)
        return slope[i, x] + (v - i) * (slope[i + 1, x] - slope[i, x])

    def sweep(direction):
        v = seed
        for x in range(w) if direction == 1 else reversed(range(w)):
            v = np.where((column == x)[:, None], seed, v)
            active = (x - column) * direction >= 0
            y[active, :, x] = v[active]
            if 0 <= x + direction < w:
                first = direction * sample(x, v)
                v = v + 0.5 * (first + direction * sample(x + direction, v + first))

    sweep(1)
    sweep(-1)
    return y


def compare(y, marks):
    """Overlap of three transported seed bands in the common interval."""
    x0, x1 = int(np.ceil(marks[0, 0])), int(np.floor(marks[1:, 0].min()))
    rays = y[..., x0 : x1 + 1]
    # Give the two ends equal say, even where the sheets run together.
    p, a, b = rays[:, 2]
    widths = (rays[:, -1] - rays[:, 0]) / 2
    wa, wb = np.hypot(widths[0], widths[1:])
    da, db = abs(p - a), abs(p - b)
    advantage = (db - da) / (4 + 0.5 * (wa + wb) + da + db)
    ends = np.r_[advantage[:8], advantage[-8:]]
    return 0.5 * (ends.mean() + advantage.mean())


def choose(volume, marks):
    """Input z,y,x sections and three (x,y) points in P, A, B order."""
    v = np.asarray(volume, dtype="f4")
    marks = np.asarray(marks, dtype=float)
    if v.ndim != 3 or min(v.shape) < 1 or marks.shape != (3, 2):
        raise ValueError("Expected a stack and three 2-D points")
    if not np.isfinite(v).all() or not np.isfinite(marks).all():
        raise ValueError("Non-finite input")
    if (
        (marks < 0).any()
        or (marks > np.array(v.shape[:0:-1]) - 1).any()
        or v.shape[1] < 2
    ):
        raise ValueError("Marks must be in the strip")
    if marks[1:, 0].min() < marks[0, 0] + 8:
        raise ValueError("Rectify with P at least eight pixels before both branches")
    if np.array_equal(marks[1], marks[2]):
        raise ValueError("Need distinct branches")
    center = v[len(v) // 2 : len(v) // 2 + 1]
    votes = []
    curves = []
    for views, blur, radius in [
        (center, 1, 2.5),
        (v, 0.85, 2.5),
        (v, 1.3, 4.5),
        (v, 2.2, 6.5),
        (v.mean(axis=0, keepdims=True), 1.3, 3.5),
    ]:
        y = march(field(views, blur, radius), marks)
        votes.append(compare(y, marks))
        curves.append(y[:, 2])
    score = float((np.median(votes) + np.mean(votes)) / 2)
    confidence = abs(score) / (1 + 3 * np.std(votes))
    return Decision(
        score, float(confidence), np.median(curves, axis=0), np.asarray(votes)
    )
