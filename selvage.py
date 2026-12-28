"""Find facing boundaries of cropped turn maps in the same native CT frame."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


def largest_sheet(xyz):
    live = np.isfinite(xyz).all(-1) & (xyz > 0).all(-1)
    faces = live[:-1, :-1] & live[1:, :-1] & live[:-1, 1:] & live[1:, 1:]
    labels, count = label(faces)
    if not count:
        return faces
    return labels == 1 + np.bincount(labels.ravel())[1:].argmax()


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def norm(x):
    return np.sqrt(dot(x, x))


def unit(x):
    return x / np.maximum(norm(x), 1e-8)[:, None]


@dataclass
class Margin:
    row: np.ndarray
    col: np.ndarray
    mid: np.ndarray
    down: np.ndarray
    along: np.ndarray
    normal: np.ndarray


def margin(xyz, paper, faces, step, side, inset=0):
    """One exposed vertical edge per face row. side +1 faces right."""
    _height, width = faces.shape
    y = np.flatnonzero(faces.any(1))
    edge = width - faces[y, ::-1].argmax(1) if side == 1 else faces[y].argmax(1)
    x = edge - side * inset
    inner = x - side
    ok = (inner >= 0) & (inner <= width) & (side * (x / width - 0.5) > 0.15)
    for k in range(inset + 1):
        ok &= faces[y, np.clip(edge - (side == 1) - side * k, 0, width - 1)]
    y, x, inner = y[ok], x[ok], inner[ok]
    clean = paper[y, x] & paper[y + 1, x] & paper[y, inner] & paper[y + 1, inner]
    a, b, c, d = (
        xyz[i, j] / step for i, j in ((y, x), (y + 1, x), (y, inner), (y + 1, inner))
    )
    down = b - a
    along = ((a - c) + (b - d)) * (side / 2)
    normal = unit(np.cross(along, down))
    good = clean & (abs(norm(down) - 1) < 0.35) & (abs(norm(along) - 1) < 0.35)
    good &= abs(dot(unit(along), unit(down))) < 0.35
    return Margin(*(v[good] for v in (y, x, (a + b) * 0.5, down, along, normal)))


def facing(left, right):
    """Candidate bridges between two boundary edges, in mesh-pitch units."""
    near = cKDTree(left.mid + 0.5 * left.along).sparse_distance_matrix(
        cKDTree(right.mid - 0.5 * right.along), 1.15, output_type="coo_matrix"
    )
    i, j = near.row, near.col
    a, b = left, right
    u = b.mid[j] - a.mid[i]
    delta = 0.5 * (b.down[j] - a.down[i])
    valid = (dot(a.normal[i], b.normal[j]) > 0.93) & (
        dot(unit(a.down[i]), unit(b.down[j])) > 0.90
    )
    off = np.zeros(len(i))
    for m, k in ((a, i), (b, j)):
        for v in (u + delta, u - delta):
            off = np.maximum(off, abs(dot(v, m.normal[k])))
            valid &= (dot(v, unit(m.along[k])) > 0.43) & (norm(v) < 1.9)
            valid &= abs(dot(unit(v), unit(m.down[k]))) < 0.73
    valid &= off < 0.16
    return i[valid], j[valid], off[valid], near.data[valid]


def concatenate(edges):
    arrays = [
        np.concatenate([getattr(edge, key) for edge in edges])
        for key in Margin.__annotations__
    ]
    owners = np.repeat(np.arange(len(edges)), [len(edge.row) for edge in edges])
    return Margin(*arrays), owners


def monotone(rc, cost):
    """Maximum ordered set. Two bridges may touch only at a complete shared edge."""
    if not len(rc):
        return np.empty(0, int)
    order = np.lexsort((cost, rc[:, 2], rc[:, 0]))
    a, x, b, y = rc[order].T
    scores = np.zeros(len(a))
    previous = np.full(len(a), -1)
    for k in range(len(a)):
        skip = (a[:k] + 1 < a[k]) & (b[:k] + 1 < b[k])
        next_row = (a[:k] + 1 == a[k]) & (b[:k] + 1 == b[k])
        touch = next_row & (x[:k] == x[k]) & (y[:k] == y[k])
        candidates = np.flatnonzero(skip | touch)
        scores[k] = 1 - cost[order[k]] * 0.1
        if len(candidates):
            prev = candidates[np.argmax(scores[candidates])]
            scores[k] += scores[prev]
            previous[k] = prev
    chosen = []
    k = scores.argmax()
    while k >= 0:
        chosen.append(order[k])
        k = previous[k]
    return np.array(chosen[::-1])


@dataclass
class StripJoin:
    src: int
    dst: int
    rc: np.ndarray
    normal_error: np.ndarray


def links(ends, starts, minimum=8):
    """Test all ordered pairs with a single spatial index, before looking at IDs."""
    if len(ends) != len(starts) or len(starts) < 2 or minimum < 2:
        raise ValueError(
            "Need both margins for each map and at least two supporting rows"
        )
    a, x = concatenate(ends)
    b, y = concatenate(starts)
    i, j, err, miss = facing(a, b)
    n = len(ends)
    pairs = x[i] * n + y[j]
    idx = np.argsort(pairs, kind="stable")
    keys, offset, counts = np.unique(pairs[idx], return_index=True, return_counts=True)
    for key, first, count in zip(keys, offset, counts, strict=True):
        src, dst = divmod(int(key), n)
        if src == dst or count < minimum:
            continue
        z = idx[first : first + count]
        rc = np.column_stack((a.row[i[z]], a.col[i[z]], b.row[j[z]], b.col[j[z]]))
        keep = monotone(rc, miss[z] + 4 * err[z])
        if len(keep) < minimum or np.ptp(rc[keep, ::2], axis=0).min() < 2 * minimum - 1:
            continue
        yield StripJoin(src, dst, rc[keep], err[z[keep]])


def paths(joins):
    """Abstain at competing edges or cycles. Never use an input index as a tie-break."""
    from collections import Counter

    joins = list(joins)
    outgoing = Counter(s.src for s in joins)
    incoming = Counter(s.dst for s in joins)
    unambiguous = {s.src: s for s in joins if outgoing[s.src] == incoming[s.dst] == 1}
    starts = set(unambiguous) - {s.dst for s in unambiguous.values()}
    for i in sorted(starts):
        run = []
        while i in unambiguous:
            run.append(unambiguous[i])
            i = run[-1].dst
        yield run
