"""Check the deformation between two visible shoulders before crossing a gap."""

import numpy as np

from flank_local import correct
from flanks import transfer


def shoulder(a, center, pitch):
    """Take a 1.2 mm ribbon measured from the end nearest the missing band."""
    distance = np.abs(a[:, 0] - center)
    return a[(distance - distance.min()) * pitch <= 1.2]


def probe(a, center, pitch, balanced):
    """Compare two fits at fixed probes independent of the points to be scored."""
    left = shoulder(a[a[:, 0] < center], center, pitch)
    right = shoulder(a[a[:, 0] > center], center, pitch)
    if min(len(left), len(right)) * pitch**2 < 1:
        return None
    ends = [np.median(x[:, :2], axis=0) for x in (left, right)]
    points = np.linspace(*ends, 5)[1:-1]
    dense = transfer(a, center, pitch, mode="dense")
    distance = np.linalg.norm(balanced(points) - dense(points), axis=1) * pitch
    return dense if distance.max() > 1.5 else None


def predict(visible, queries, center, pitch):
    """Predict left positions from visible anchors and right positions only."""
    a = np.asarray(visible, float)
    a = a[np.abs(a[:, 0] - center) * pitch <= 15, :4]
    balanced = transfer(a, center, pitch)
    base = correct(a, queries, center, pitch, balanced)
    alternate = probe(a, center, pitch, balanced)
    if alternate is not None:
        return base + 0.9 * (alternate(queries) - base)
    flexible = transfer(a, center, pitch, mode="flexible")
    delta = flexible(queries) - base
    size = np.linalg.norm(delta, axis=1) * pitch
    return base + (0.6 * np.exp(-0.5 * (size / 0.1) ** 2))[:, None] * delta
