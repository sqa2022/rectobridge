"""Select grid-aligned cuts supported by a two-sided seam."""

from dataclasses import dataclass

import numpy as np

from passage_edges import dot, length, unit
from passage_input import faces


@dataclass
class Cut:
    a: int  # last column retained in the left grid
    b: int  # first column retained in the right grid
    shift: int  # add to left row to find the right row
    rows: np.ndarray  # retained left vertices, in source coordinates


def quality(a, b, pitch, i, x, j, y):
    """Compare the proposed edge to a one-step continuation of its neighbours."""
    p = a[i, x]
    q = b[j, y]
    left = (p - a[i, x - 1]) / pitch
    right = (b[j, y + 1] - q) / pitch
    edge = (q - p) / pitch
    along = unit(left + right)
    down = (a[i + 1, x] - p + b[j + 1, y] - q) / (2 * pitch)
    normal = unit(np.cross(along, down))
    error = length(edge - (left + right) / 2)
    good = (abs(length(edge) - 1) < 0.55) & (error < 0.62)
    good &= (dot(unit(left), unit(right)) > 0.7) & (length(down) > 0.4)
    good &= (abs(dot(normal, edge)) < 0.25) & (abs(dot(along, unit(down))) < 0.75)
    return good, error


def proposals(a, b, pitch, contacts):
    i, x, j, y = contacts.T
    # Overlap can put the next vertex either inside b or on its first column.
    dy, dx = np.mgrid[-1:2, 0:4].reshape(2, -1)
    i, x, j, y = (
        v.ravel()
        for v in np.broadcast_arrays(
            i[:, None], x[:, None], j[:, None] + dy, y[:, None] + dx
        )
    )
    keep = (x > 0) & (j >= 0) & (j + 1 < len(b)) & (y + 1 < b.shape[1])
    i, x, j, y = (v[keep] for v in (i, x, j, y))
    ok, error = quality(a, b, pitch, i, x, j, y)
    if not ok.any():
        return []
    keys = np.column_stack((x, y, j - i, i))[ok]
    keys, ids = np.unique(keys, axis=0, return_index=True)
    cuts, group, n = np.unique(
        keys[:, :3], axis=0, return_inverse=True, return_counts=True
    )
    cost = np.bincount(group, weights=error[ok][ids])
    return [
        tuple(map(int, cuts[k])) for k in np.argsort(cost - 2 * n)[:12] if n[k] >= 3
    ]


def sustained(rows, minimum=4):
    groups = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    return np.concatenate([g for g in groups if len(g) >= minimum] + [rows[:0]])


def cut(a, b, pitch, contacts):
    """Keep supported runs of four or more vertices. Never interpolate a gap."""
    best = None
    for x, y, shift in proposals(a, b, pitch, contacts):
        i = np.arange(max(0, -shift), min(len(a), len(b) - shift) - 1)
        if len(i) < 4:
            continue
        j = i + shift
        ok, _ = quality(a, b, pitch, i, x, j, y)
        close = (abs(contacts[:, 1] - x) <= 1) & (abs(contacts[:, 3] - y) <= 3)
        close &= abs(contacts[:, 2] - contacts[:, 0] - shift) <= 1
        ok &= np.isin(i, contacts[close, 0])
        ribbon = np.column_stack(
            (a[i[0] : i[-1] + 2, x - 1 : x + 1], b[j[0] : j[-1] + 2, y : y + 2])
        )
        cells = (faces(ribbon, pitch) > 0).all(axis=1)
        # Separate rejected quads even when both neighbours are valid.
        rows = sustained(i[ok & cells])
        if len(rows) and (best is None or len(rows) > len(best.rows)):
            best = Cut(x, y, shift, rows)
    return best
