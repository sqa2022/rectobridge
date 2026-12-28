"""Trace a single mark from a small grid of nearby launch sites."""

from itertools import product

import numpy as np

from march_local import batches, sample_at, supported
from radial import connected
from slab import Sheet

RADIUS = 20
SIDE = 2 * RADIUS + 1


def seeds(v, center, depth):
    """Use the measured depth near the mark and bounded M7 peaks nearby."""
    for y, x in product(range(-12, 13, 6), repeat=2):
        i, j = center + (y, x)
        if not (2 <= i < v.shape[0] - 2 and 2 <= j < v.shape[1] - 2):
            continue
        if not (y or x):
            for k in range(depth - 4, depth + 5):
                if 2 <= k < 2 * v.shape[-1]:
                    yield i, j, k
            continue
        # Measured in half mask voxels, allowing the steepest starting plane.
        limit = 10 + 3 * (abs(y) + abs(x))
        q = np.diff(np.pad((v[i, j] > 0).astype("i1"), 1))
        for a, b in zip(np.flatnonzero(q > 0), np.flatnonzero(q < 0), strict=True):
            k = a + b - 1
            if a and b < v.shape[-1] and b - a <= 6 and abs(k - depth) <= limit:
                yield i, j, k


def align(grid, offset):
    """Translate to the common footprint, without wrapping or interpolating."""
    y, x = offset
    out = np.zeros_like(grid)
    out[max(y, 0) : SIDE + min(y, 0), max(x, 0) : SIDE + min(x, 0)] = grid[
        max(-y, 0) : SIDE - max(y, 0), max(-x, 0) : SIDE - max(x, 0)
    ]
    return out


def tracks(kernel, v, center, mark, limit=5):
    """Keep one crossing per start so a thick ridge cannot win by repetition."""
    sites = np.asarray(list(seeds(v, center, round(mark[2] / 2))), dtype="i4")
    target = mark[:2] / 8 - center / 2 + RADIUS
    best = {}
    for starts, grids, counts in batches(kernel, v, sites, RADIUS):
        for i in np.flatnonzero(supported(counts)):
            offset = (starts[i, :2] - center) // 2
            z = sample_at(grids[i : i + 1], *(target - offset))[0]
            err = abs(z - mark[2])
            key = tuple(offset)
            if err <= limit and (key not in best or err < best[key][0]):
                best[key] = err, align(grids[i], offset), counts[i]
    return list(best.values())


def rank(traces):
    """Choose a single grid with broad agreement and good off-sheet contrast."""
    error, grids, counts = zip(*traces, strict=True)
    z = np.stack(grids)
    valid = z > 0
    size = valid.sum((1, 2))
    both = np.array([(valid & own).sum() for own in valid]) - size
    close = np.array([((np.abs(z - a) <= 3) & valid & (a > 0)).sum() for a in z]) - size
    _, n, hits, inner, outer = np.asarray(counts).T
    quality = (hits - 0.4 * (inner + outer)) / (n + 200) - 0.04 * np.asarray(error)
    score = close / (both + 1600) + 0.6 * quality
    k = score.argmax()
    info = {
        "score": float(score[k]),
        "starts": len(traces),
        "agreement": int(close[k]),
        "common": int(both[k]),
        "offset_error": float(error[k]),
        "status": "supported"
        if len(traces) >= 3 and both[k] >= 200 and close[k] >= 0.65 * both[k]
        else "review",
    }
    return z[k], info


def correct(depth, target, expected, extent):
    """Constrain the chosen surface near the mark without filling gaps."""
    delta = expected - sample_at(depth[None], *target)[0]
    y, x = np.ogrid[: depth.shape[0], : depth.shape[1]]
    r2 = (y - target[0]) ** 2 + (x - target[1]) ** 2
    # Taper between narrow and broad corrections so rounding a user mark
    # cannot switch the whole patch abruptly at five voxels.
    mix = np.clip(abs(delta) - 4, 0, 1)
    sigma = 6 * (1 + mix)
    shift = np.clip(delta, -5, 5) * (0.4 + 0.6 * mix) * np.exp(-r2 / (2 * sigma**2))
    moved = np.rint(4 * (depth + shift)) / 4
    good = (depth > 0) & (moved > 0) & (moved <= 4 * (extent - 1))
    return np.where(good, moved, depth).astype("f")


def focus(kernel, mask, point, *, anchor=False):
    """Return at most one edge-connected chart per axis through a local XYZ."""
    point = np.asarray(point, float)
    if (
        point.shape != (3,)
        or not np.isfinite(point).all()
        or np.any(point < 0)
        or np.any(point >= 4 * np.array(mask.shape)[::-1])
    ):
        raise ValueError("Use XYZ within the survey region")
    # One small crop also bounds the cost of the transposed pass.
    mid = np.rint(point[::-1] / 8).astype(int) * 2
    lo = np.maximum(mid - 96, 0)
    box = mask[tuple(slice(a, b + 97) for a, b in zip(lo, mid, strict=True))]
    answers = []
    for axis in (0, 1):
        order = [2, 1 - axis, axis]
        v = np.ascontiguousarray(box.swapaxes(1, 2) if axis else box)
        origin = lo[::-1][order]
        mark = point[order] - 4 * origin
        center = np.rint(mark[:2] / 8).astype(int) * 2
        traces = tracks(kernel, v, center, mark, limit=8 if anchor else 5)
        if not traces:
            continue
        depths, info = rank(traces)
        if anchor:
            # A mark may sit on the edge rather than the middle of a thick peak.
            if info["offset_error"] > 5 and info["status"] != "supported":
                close = [t for t in traces if t[0] <= 5]
                if not close:
                    continue
                depths, info = rank(close)
            if info["offset_error"] > 4:
                info["status"] = "review"
            target = mark[:2] / 8 - center / 2 + RADIUS
            depths = correct(depths, target, mark[2], v.shape[2])
            info["fallback"] = info["offset_error"] > 5
            info["adjusted_error"] = float(
                abs(sample_at(depths[None], *target)[0] - mark[2])
            )
        corner = (center + origin[:2]) // 2 - RADIUS
        where = np.floor(point[order[:2]] / 8).astype(int) - corner
        # Clipping to the common square can disconnect an arm of a curved patch.
        for i, j, data in connected(np.where(depths > 0, depths, np.nan)):
            y, x = where - (i, j)
            if y < 0 or x < 0 or np.count_nonzero(data[y : y + 2, x : x + 2]) != 4:
                continue
            data[data > 0] += 4 * origin[2]
            row, col = corner + (i, j)
            sheet = Sheet(axis, int(row), int(col), data, 0.0)
            answers.append((sheet, dict(info, axis=axis)))
            break
    return sorted(answers, key=lambda item: -item[1]["score"])
