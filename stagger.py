"""Stitch independently traced grids sampled four native voxels apart."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, label, maximum_filter

from radial import Kernels
from slab import STEP, Sheet, pieces, save, sheets
from survey import ROOT, checksums, volume

OFFSETS = {0: (0, 0, 0), 4: (4, 4, 4), "xy": (0, 4, 4)}


def shift(v, phase=4):
    """Offset selected axes by one level-two voxel, without wrapping."""
    if phase == 0:
        return v
    k = OFFSETS[phase][0] // 4
    shifted = np.zeros_like(v)
    shifted[: len(v) - k, :-1, :-1] = v[k:, 1:, 1:]
    return shifted


def fit(patch, y, x):
    """Fit a depth plane to the available points in each five-by-five patch."""
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, 25)
    h = np.pad(patch, 2)[y[:, None] + 2 + dy, x[:, None] + 2 + dx]
    w = (h > 0) / (1 + dy**2 + dx**2)
    w /= w.sum(1)[:, None]

    def mean(value):
        return (value * w).sum(1)

    # Solve the centred 2x2 normal equations with a weak slope penalty.
    u, v, m = mean(dy), mean(dx), mean(h)
    a = mean(dy * dy) - u * u + 0.027
    b = mean(dy * dx) - u * v
    c = mean(dx * dx) - v * v + 0.027
    d = mean(dy * h) - u * m
    e = mean(dx * h) - v * m
    det = a * c - b * b
    sy, sx = (c * d - b * e) / det, (a * e - b * d) / det
    prior = m - u * sy - v * sx
    loss = mean((h - prior[:, None] - sx[:, None] * dx - sy[:, None] * dy) ** 2)
    usable = (det > 0.035) & (loss < 4) & (sx * sx + sy * sy < 180)
    return prior, loss, usable, h[:, (abs(dy) <= 1) & (abs(dx) <= 1)]


def grow(s, v, steps=5):
    """Walk the rim while a local plane and nearby measured ridges agree."""
    if not 0 <= steps <= 8:
        raise ValueError("Use zero to eight steps")
    f = np.pad(s.depth, steps)
    row = s.row - steps
    col = s.column - steps
    axis = v.swapaxes(1, 2) if s.axis else v
    trusted = f > 0
    kernel = np.ones((3, 3), "u1")
    for _ in range(steps):
        counts = convolve((f > 0).astype("u1"), kernel, mode="constant")
        y, x = np.nonzero((f == 0) & (counts >= 2))
        interior = (
            (y + row >= 0)
            & (x + col >= 0)
            & (y + row < len(axis) // 2)
            & (x + col < axis.shape[1] // 2)
        )
        y, x = y[interior], x[interior]
        if not len(y):
            break
        prior, loss, valid, near = fit(f, y, x)
        valid &= (prior > 0) & (prior < axis.shape[2] * 4)
        bins = np.rint(prior * 0.25).astype(int)[:, None] + np.arange(-2, 3)
        live = (
            axis[
                (y[:, None] + row) * 2,
                (x[:, None] + col) * 2,
                bins.clip(0, axis.shape[2] - 1),
            ]
            > 0
        )
        support = live & (abs(4 * bins - prior[:, None]) < 5)
        hit = support.any(1)
        obs = (support * bins).sum(1) * 4 / support.sum(1).clip(1)
        new = np.where(hit, 0.65 * prior + 0.35 * obs, prior)
        agree = np.all((near == 0) | (abs(new[:, None] - near) < 17), 1)
        # A one-cell bridge at a pinhole cannot support another bridge.
        seen = convolve(trusted.astype("u1"), kernel, mode="constant")[y, x]
        take = valid & agree & (hit | ((seen >= 2) & (loss < 2)))
        if not take.any():
            break
        f[y[take], x[take]] = np.clip(new[take], 1, axis.shape[2] * 4 - 1)
        trusted[y[take], x[take]] = hit[take]
    ys, xs = np.nonzero(f)
    top, left = ys.min(), xs.min()
    crop = f[top : ys.max() + 1, left : xs.max() + 1]
    return Sheet(
        s.axis, int(row + top), int(col + left), np.round(crop * 4) * 0.25, s.area
    )


def project(s, src=4, dest=0):
    """Translate between staggered origins, requiring every contributing vertex."""
    dz, dy, dx = np.subtract(OFFSETS[src], OFFSETS[dest])
    dc, dr = (dx, dy) if s.axis else (dy, dx)
    h, w = int(bool(dz)), int(bool(dc))
    q = s.depth
    corners = [
        q[i : i + len(q) - h, j : j + q.shape[1] - w]
        for i in range(h + 1)
        for j in range(w + 1)
    ]
    valid = np.minimum.reduce(corners) > 0
    f = np.where(
        valid, np.rint(sum(corners) * (4 / len(corners))) / 4 + int(dr), 0
    ).clip(0)
    return Sheet(s.axis, s.row + int(dz > 0), s.column + int(dc > 0), f, s.area)


def propose(left, right, shape, required=26):
    """Vote by depth bin. Each vote is rechecked against continuous depths."""
    for axis in range(2):
        # The small extra bin covers half-open depth bounds at the far edge.
        z, y, x = np.asarray(shape) // 2
        extent = (z, x, y + 1) if axis else (z, y, x + 1)
        slots = np.zeros(extent, "i4")

        def keys(s):
            i, j, h = s.coords()
            return i, j, np.rint(h / STEP).astype(int)

        for u, s in enumerate(left):
            if s.axis == axis:
                slots[keys(s)] = u + 1
        for v, s in enumerate(right):
            if s.axis != axis:
                continue
            i, j, h = keys(s)
            candidates = slots[i, j, h]
            ids, votes = np.unique(candidates[candidates > 0], return_counts=True)
            for u, n in zip(ids, votes, strict=True):
                if n >= required:
                    yield int(n), int(u) - 1, len(left) + v


def trace_phase(mask, pitch, kernel):
    """Keep the two independent views until after contact matching."""
    from slab import trace

    for a in (0, 1):
        for s in trace(mask, a, pitch, kernel, 0.023, 124, 4):
            grown = grow(s, mask, 6)
            depth = grown.depth
            yield from pieces(
                np.where(depth > 0, depth, np.nan),
                grown.row,
                grown.column,
                a,
                pitch,
                0.023,
            )


def sweep(region, mask, kernel, folder, phases=(0, 4)):
    """Write one ordinary slab archive per grid phase."""
    origin = np.array(region["zyx"]) * 768
    for phase in phases:
        out = folder / (region["scroll"] + f"-{phase}.zip")
        v = shift(mask, phase)
        meta = save(
            out,
            origin + OFFSETS[phase],
            trace_phase(v, region["pitch"], kernel),
            dict(region, phase=phase, level=2, minimum=0.023, steps=6, cost_limit=124),
        )
        print(out.name, len(meta["sheets"]), flush=True)


def patch(grid, row, col, donor):
    """Borrow vertices attached to a mutually consistent contact region."""
    y, x = max(row, donor.row), max(col, donor.column)
    h = min(row + len(grid), donor.row + len(donor.depth)) - y
    w = min(col + grid.shape[1], donor.column + donor.depth.shape[1]) - x
    if h < 4 or w < 4:
        return 0
    target = grid[y - row : y - row + h, x - col : x - col + w]
    sample = donor.depth[
        y - donor.row : y - donor.row + h, x - donor.column : x - donor.column + w
    ]
    match = (target > 0) & (sample > 0)
    agree = match & (abs(target - sample) <= 3)

    def faces(mask):
        return mask[:-1, :-1] & mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]

    collar = faces(agree)
    if collar.sum() < 12:
        return 0
    # A disagreement between two tracks cuts the donor in two. A contact
    # on one side of the fault gives no evidence for the other side.
    conflict = match & ~agree
    safe = (sample > 0) & ~maximum_filter(conflict, 3, mode="constant")
    tags, count = label(faces(safe))
    counts = np.bincount(tags[collar], minlength=count + 1)
    counts[0] = 0
    use = counts[tags] >= 8
    if not use.any():
        return 0
    take = np.zeros_like(safe)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        take[dy : dy + h - 1, dx : dx + w - 1] |= use
    yy, xx = np.nonzero(take & (target == 0))
    if not len(yy):
        return 0
    depth = sample[yy, xx]
    iy, ix = yy + y - row, xx + x - col
    good = np.ones(len(depth), bool)
    for sy, sx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        other = grid[
            (iy + sy).clip(0, len(grid) - 1), (ix + sx).clip(0, grid.shape[1] - 1)
        ]
        good &= (other == 0) | (abs(other - depth) <= 16)
    grid[iy[good], ix[good]] = depth[good]
    return int(good.sum())


def combine(base, neighbors, pitch, radius=14):
    """Keep the connected component containing the original anchor chart."""
    if not neighbors:
        return base
    row = max(0, base.row - radius)
    col = max(0, base.column - radius)
    d = base.depth
    y, x = base.row - row, base.column - col
    grid = np.zeros((len(d) + y + radius, d.shape[1] + x + radius), "f")
    grid[y : y + len(d), x : x + d.shape[1]] = d
    added = 0
    for donor in neighbors:
        if base.axis != donor.axis:
            raise ValueError("Expected co-oriented charts")
        added += patch(grid, row, col, donor)
    if not added:
        return base
    face = (d[:-1, :-1] > 0) & (d[1:, 1:] > 0) & (d[1:, :-1] > 0) & (d[:-1, 1:] > 0)
    i, j = np.unravel_index(face.argmax(), face.shape)
    for s in pieces(np.where(grid > 0, grid, np.nan), row, col, base.axis, pitch, 0):
        a, b = base.row + i - s.row, base.column + j - s.column
        if a >= 0 and b >= 0 and (s.depth[a : a + 2, b : b + 2] > 0).sum() == 4:
            return s
    raise RuntimeError("Lost the anchor face")


def neighbors(groups, shape):
    """Keep contact IDs, so only one projection has to be resident at a time."""
    from itertools import combinations

    contacts = defaultdict(list)
    for a, b in combinations(groups, 2):
        left = groups[a]
        view = [project(t, b, a) for t in groups[b]]
        for _, i, j in sorted(propose(left, view, shape), reverse=True):
            k = j - len(left)
            contacts[a, i, b].append(k)
            contacts[b, k, a].append(i)
        del view
    for phase, src in groups.items():
        by_id = defaultdict(list)
        for other, charts in groups.items():
            if other == phase:
                continue
            view = [project(t, other, phase) for t in charts]
            for i in range(len(src)):
                by_id[i].extend(view[k] for k in contacts[phase, i, other][:4])
        for i, s in enumerate(src):
            yield phase, i, s, by_id[i]


def load_phase(region, folder, phase):
    origin = np.array(region["zyx"]) * 768 + OFFSETS[phase]
    path = folder / (region["scroll"] + f"-{phase}.zip")
    out = []
    for o, _, s in sheets(path):
        if not np.array_equal(o, origin):
            raise ValueError("Unexpected origin")
        out.append(s)
    return out


def stitch(region, folder, phases=(0, 4)):
    groups = {k: load_phase(region, folder, k) for k in phases}
    shape = np.asarray(region["blocks"]) * 192
    for phase, idx, s, donors in neighbors(groups, shape):
        yield phase, idx, s, combine(s, donors, region["pitch"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll")
    p.add_argument(
        "--xy", action="store_true", help="Include a third view at offset (0,4,4)"
    )
    cmd = p.add_subparsers(dest="cmd", required=True)
    make = cmd.add_parser("trace")
    make.add_argument("cache", type=Path)
    make.add_argument("phases", type=Path)
    make.add_argument("--library", type=Path, required=True)
    join = cmd.add_parser("join")
    join.add_argument("phases", type=Path)
    join.add_argument("result", type=Path)
    a = p.parse_args()
    phases = tuple(OFFSETS) if a.xy else (0, 4)
    boxes = json.loads((ROOT / "survey-boxes.json").read_bytes())
    region = next((r for r in boxes if r["scroll"] == a.scroll), None)
    if not region:
        p.error("Select one of the survey regions")
    if a.cmd == "trace":
        a.phases.mkdir(exist_ok=True, parents=True)
        mask = volume(region, a.cache, checksums(ROOT / "survey-blocks.csv"))
        sweep(region, mask, Kernels(a.library), a.phases, phases)
    else:
        a.result.mkdir(exist_ok=True, parents=True)
        groups = {k: [] for k in phases}
        for phase, _, _, s in stitch(region, a.phases, phases):
            groups[phase].append(s)
        for phase, group in groups.items():
            out = a.result / (a.scroll + f"-{phase}.zip")
            save(
                out,
                np.array(region["zyx"]) * 768 + OFFSETS[phase],
                group,
                dict(
                    region,
                    phase=phase,
                    joined=True,
                    phases=phases,
                    level=2,
                    minimum=0.023,
                    steps=6,
                    cost_limit=124,
                ),
            )
            print(out.name, len(group))


if __name__ == "__main__":
    main()
