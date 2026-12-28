"""Attach more than one fragment to a rim when they occupy disjoint rows."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

from band_join import sector_width
from radial import Patch, area_cm2, connected
from roll import agreement, evidence


def supported(left, right):
    """Require twice as many complete faces for an extra branch."""
    weights = evidence(left, right)
    main = linear_sum_assignment(weights, maximize=True)
    keep = weights >= 32
    keep[main] = weights[main] > 0
    for i, j in zip(*np.nonzero(keep), strict=True):
        yield left[i], right[j], int(weights[i, j])


def close(p, q):
    """Test if two pieces in one sector overlap or could form new faces."""
    top, left = max(p.row - 1, q.row), max(p.column - 1, q.column)
    bottom = min(p.row + len(p.radius) + 1, q.row + len(q.radius))
    right = min(p.column + p.radius.shape[1] + 1, q.column + q.radius.shape[1])
    if top >= bottom or left >= right:
        return False
    a = binary_dilation(np.pad(p.radius > 0, 1), np.ones((3, 3), bool))
    a = a[
        top - p.row + 1 : bottom - p.row + 1, left - p.column + 1 : right - p.column + 1
    ]
    b = q.radius[top - q.row : bottom - q.row, left - q.column : right - q.column]
    return bool(np.any(a & (b > 0)))


def share(a, b, width):
    if a.column + a.radius.shape[1] != width or b.column != 0:
        return False
    top = max(a.row, b.row)
    end = min(a.row + len(a.radius), b.row + len(b.radius))
    if top >= end:
        return False
    return bool(
        np.any(
            (a.radius[top - a.row : end - a.row, -1] > 0)
            & (b.radius[top - b.row : end - b.row, 0] > 0)
        )
    )


def compatible(a, b, local, width, allowed):
    """Additional contacts created by the union must also have evidence."""
    for i, u in a.items():
        for j, v in b.items():
            if u == v and close(local[i], local[j]):
                return False
            if abs(u - v) == 1:
                a_id, b_id = (i, j) if u < v else (j, i)
                if (a_id, b_id) not in allowed and share(
                    local[a_id], local[b_id], width
                ):
                    return False
    return True


def forest(local, width, edges):
    owner = [{i: 0} for i in range(len(local))]
    for i, j in sorted(edges, key=lambda pair: -edges[pair]):
        a, b = owner[i], owner[j]
        if a is b:
            continue
        shift = a[i] + 1 - b[j]
        placed = {k: t + shift for k, t in b.items()}
        if not compatible(a, placed, local, width, edges):
            continue
        a.update(placed)
        for k in b:
            owner[k] = a
    for i, group in enumerate(owner):
        if i == min(group):
            yield group


def fuse(local, width, group):
    first = min(group.values())
    start = min((u - first) * width + local[k].column for k, u in group.items())
    end = max(
        (u - first) * width + local[k].column + local[k].radius.shape[1]
        for k, u in group.items()
    )
    lo = min(local[k].row for k in group)
    hi = max(local[k].row + len(local[k].radius) for k in group)
    if (hi - lo) * (end - start) > 12_000_000:
        return
    r = np.zeros((hi - lo, end - start), "u2")
    for k, u in group.items():
        p = local[k]
        x = (u - first) * width + p.column - start
        target = r[p.row - lo : p.row - lo + len(p.radius), x : x + p.radius.shape[1]]
        np.copyto(target, p.radius, where=p.radius > 0)
    for x in range(width - start, r.shape[1], width):
        sides = r[:, x - 2 : x + 2].astype("f") / 8
        sides[sides == 0] = np.nan
        keep = agreement(sides[:, 1::-1], sides[:, 2:])
        r[~keep & (r[:, x - 1] > 0), x] = 0
    parts = list(connected(np.where(r > 0, r, np.nan)))
    if len(parts) != 1:
        return
    y, x, component = parts[0]
    # Removing an unsupported boundary sample may erode its one-ring too.
    kept = np.zeros(r.shape, bool)
    kept[y : y + len(component), x : x + component.shape[1]] = component > 0
    for k, u in group.items():
        p = local[k]
        left = (u - first) * width + p.column - start
        mask = kept[
            p.row - lo : p.row - lo + len(p.radius), left : left + p.radius.shape[1]
        ]
        if mask[p.radius > 0].mean() < 0.99:
            return
    return Patch(lo + y, start + x, component.astype("u2"))


def assemble(items, links, count):
    grid = items[0][0]
    width = sector_width(grid, count)
    local = [replace(p, column=p.column % width) for g, info, p in items]
    edges = {(a.key, b.key): n for a, b, n in links}
    for group in forest(local, width, edges):
        ids = sorted(group, key=lambda i: (group[i], i))
        if len(ids) > 1:
            part = fuse(local, width, group)
            if part is not None:
                origin = items[ids[0]][2].column // width * width
                part = replace(part, column=part.column + origin)
                area = area_cm2(part.xyz(grid), grid.voxel_um)
                if area >= sum(items[k][1]["cm2"] for k in ids):
                    yield part, area, ids
                    continue
        for k in ids:
            yield items[k][2], items[k][1]["cm2"], [k]
