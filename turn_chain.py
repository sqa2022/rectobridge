"""Join whole winding maps without propagating the warp from turn to turn."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
)
from windingjoin import patch
from windingjoin.geometry import compatible, match

from window_align import mapped_xyz, snap


@dataclass
class Seam:
    shift: np.ndarray
    left: np.ndarray
    right: np.ndarray
    uv: np.ndarray
    same: np.ndarray
    count: int


def anchors(a, b):
    """Exclude matches on the wrong edge, e.g. around a tear in both inputs."""
    compatible(a, b)
    if not 0.05 <= a.mm <= 0.50:
        raise ValueError("Unsupported grid pitch")
    m = match(a, b)
    width = a.ok.shape[1]
    m = m[
        (m[:, 3] - m[:, 1] > 0.40 * width)
        & (m[:, 3] > 0.48 * width)
        & (m[:, 1] < 0.52 * b.ok.shape[1])
    ]
    if len(m) < 48:
        raise patch.JoinRejected("Too few edge matches")
    delta = m[:, 2:4] - m[:, :2]
    residual = np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
    use = residual * a.mm < 2.6
    if use.sum() < 48:
        raise patch.JoinRejected("Inconsistent translations")
    return m[use, :4].astype(float), np.rint(np.median(delta[use], axis=0)).astype(int)


def warp(shape, mm, m, shift):
    """Fit the residual about an integer translation. Leave distant nodes untouched."""
    rc = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    coords = m[:, 2:4] - shift
    i, j = np.rint(coords).astype(int).T
    use = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1])
    if use.sum() < 24:
        raise patch.JoinRejected("Too little common ground")
    offsets = m[use, :2] - coords[use]
    obs = np.zeros((*shape, 3))
    np.add.at(obs, (i[use], j[use]), np.column_stack((np.ones(len(offsets)), offsets)))
    mass = gaussian_filter(obs, (0.28 / mm, 0.28 / mm, 0))
    reliable = mass[..., 0] >= 0.02
    if not reliable.any():
        raise patch.JoinRejected("Sparse matches")
    dist, index = distance_transform_edt(~reliable, return_indices=True)
    near = mass[tuple(index)]
    correction = gaussian_filter(near[..., 1:] / near[..., :1], (0.3 / mm, 0.3 / mm, 0))
    fade = np.clip((dist * mm - 0.7) / 6.5, 0, 1)[..., None]
    uv = rc + correction * (1 - fade**2 * (3 - 2 * fade))
    rows = obs[..., 0].sum(axis=1)
    axis = (obs[..., 0] * rc[..., 1]).sum(axis=1) / np.maximum(rows, 1)
    knots = np.flatnonzero(rows)
    centers = gaussian_filter1d(
        np.interp(np.arange(len(rows)), knots, axis[knots]), 0.6 / mm
    )
    supported = distance_transform_edt(rows == 0) * mm <= 0.50
    return rc, uv, centers, supported


def link(a, b):
    """Choose a supported seam on the incoming winding's integer lattice."""
    m, shift = anchors(a, b)
    rc, uv, axis, support = warp(b.ok.shape, a.mm, m, shift)
    wrap = rc.astype(int) + shift
    inside = ((wrap >= 0) & (wrap < a.ok.shape)).all(axis=-1)
    ll = np.full_like(b.xyz, np.nan)
    ll[inside] = a.xyz[tuple(wrap[inside].T)]
    for _ in range(2):
        uv = snap(ll, b, uv, a.step, True)
    rr = mapped_xyz(b, uv)
    base = (uv == rc).all(axis=-1)
    rr[base] = b.xyz[base]
    dy, dx = np.gradient(uv, axis=(0, 1))
    det = dy[..., 0] * dx[..., 1] - dy[..., 1] * dx[..., 0]
    rr[
        (det < 0.63)
        | (det > 1.53)
        | (np.linalg.norm(dy, axis=2) > 1.55)
        | (np.linalg.norm(dx, axis=2) > 1.55)
    ] = np.nan
    path, same, _, normal = patch.crossing(ll, rr, axis, rc, a.step, support)
    same &= normal < 0.1
    side = np.arange(rc.shape[1])[None, :] <= path[:, None]
    owner = np.where(side, 1, 2).astype("u1")
    owner[~np.isfinite(np.where(side, ll[..., 0], rr[..., 0]))] = 0
    patch.clean(ll, rr, owner, same, a.step)

    # Extend the cut through rows outside the overlap. Eliminate untested
    # contacts across the top and bottom of the incoming chart.
    row = np.clip(np.arange(len(a.ok)) - shift[0], 0, len(path) - 1)
    keep = np.arange(a.ok.shape[1])[None, :] <= (path[row, None] + shift[1])
    keep[tuple(wrap[inside].T)] = owner[inside] == 1
    rr[owner != 2] = np.nan
    rr[[0, -1]] = np.nan
    if patch.switches(owner)[1].any(axis=1).sum() < 16:
        raise patch.JoinRejected("Too few crossing rows")
    return Seam(shift, keep, rr, uv, same, len(m))


def profile(g, center, rows, angles):
    """Mean radius in each populated (height, angular sector) cell."""
    points = g.xyz[g.ok]
    xy = points[:, :2] - center
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    sector = np.floor((theta + np.pi) * angles / (2 * np.pi)) % angles
    keys = np.floor(points[:, 2] / rows) * angles + sector
    cells, dense = np.unique(keys, return_inverse=True)
    radii = np.bincount(dense, weights=np.linalg.norm(xy, axis=1)) / np.bincount(dense)
    return cells, radii


def order(grids, center, rows=96, angles=160):
    """Rank a complete stack by radial votes. Do not use file or turn names."""
    if (
        not 2 <= len(grids) <= 128
        or rows < 1
        or angles < 4
        or not np.isfinite(center).all()
    ):
        raise ValueError("Invalid stack or polar sampling")
    profiles = [profile(g, center, rows, angles) for g in grids]
    n = len(grids)
    votes = np.zeros((n, n))
    cells, dense = np.unique(
        np.concatenate([k for k, _ in profiles]), return_inverse=True
    )
    radius = np.full((n, len(cells)), np.nan)
    for j, (_, r) in enumerate(profiles):
        radius[j, dense[: len(r)]] = r
        dense = dense[len(r) :]
        for i in range(j):
            compatible(grids[i], grids[j])
            delta = radius[i] - radius[j]
            delta = delta[np.isfinite(delta)]
            if len(delta) < 48:
                raise ValueError("Too few cells in common to rank the stack")
            votes[i, j] = (delta > 0).mean()
            votes[j, i] = (delta < 0).mean()
    wins = (votes > 0.5).sum(axis=1)
    if sorted(wins) != list(range(n)):
        raise ValueError("Ambiguous or cyclic layer order")
    sequence = np.argsort(-wins)
    return sequence, votes[sequence[:-1], sequence[1:]], radius[sequence]


def spacing(radius, i, j):
    """Compare with neighbouring gaps in the same cells, excluding the pair itself."""
    gap = radius[i] - radius[j]
    history = []
    for k in [*range(max(0, i - 4), i), *range(j, min(len(radius) - 1, j + 4))]:
        other = radius[k] - radius[k + 1]
        shared = np.isfinite(gap + other)
        if shared.sum() >= 48 and np.median(other[shared]) >= 3:
            history.append(other)
    if len(history) < 2:
        return None
    samples = np.asarray(history)
    known = np.isfinite(gap) & (np.isfinite(samples).sum(axis=0) >= 2)
    if known.sum() < 48:
        return None
    scale = np.nanmedian(samples[:, known], axis=0)
    return float(np.median(gap[known] / np.maximum(scale, 2)))


def guard(vote, ratio):
    if vote < 0.6:
        raise patch.JoinRejected("Uncertain radial order")
    if ratio is None:
        raise patch.JoinRejected("Unknown layer spacing")
    if not 0.5 <= ratio <= 1.5:
        raise patch.JoinRejected("Unusual layer spacing")


def largest(occupied):
    """Select a single edge-connected component of complete quads."""
    faces = (
        occupied[:-1, :-1] & occupied[1:, :-1] & occupied[:-1, 1:] & occupied[1:, 1:]
    )
    ids, n = label(faces)
    if n == 0:
        raise patch.JoinRejected("No faces")
    winner = 1 + np.bincount(ids.ravel())[1:].argmax()
    cells = ids == winner
    keep = np.zeros_like(occupied)
    h, w = cells.shape
    for dy in (0, 1):
        for dx in (0, 1):
            keep[dy : dy + h, dx : dx + w] |= cells
    return keep


def trim(xyz, owner, step):
    """Apply the window shape checks to the original interiors as well."""
    for i in range(0, len(owner) - 1, 64):
        section = slice(i, i + 65)
        live = (owner[section] != 0).astype("u1")
        values = xyz[section]
        patch.clean(values, values, live, np.ones_like(live, bool), step)
        owner[section][live == 0] = 0


def assemble(grids, links):
    """Assign each vertex once. Return output XYZ, owner, source address and origins."""
    if not 2 <= len(grids) <= 128 or len(links) != len(grids) - 1:
        raise ValueError("Expected one seam between each pair of consecutive maps")
    origins = np.cumsum([[0, 0]] + [q.shift for q in links], axis=0)
    origins -= origins.min(axis=0)
    h, w = np.max(origins + [g.ok.shape for g in grids], axis=0)
    if h * w > 16_000_000:
        raise ValueError("Split the strip")
    xyz = np.full((h, w, 3), -1, "f")
    owner = np.zeros((h, w), "u1")
    uv = np.full((h, w, 2), np.nan)
    for k, g in enumerate(grids):
        r, c = origins[k]
        surface = links[k - 1].right if k else g.xyz
        valid = np.isfinite(surface[..., 0])
        if k < len(links):
            valid &= links[k].left
        i, j = np.nonzero(valid)
        target = (r + i, c + j)
        if owner[target].any():
            raise patch.JoinRejected("Overlapping placements")
        xyz[target] = surface[i, j]
        owner[target] = k + 1
        uv[target] = links[k - 1].uv[i, j] if k else np.column_stack((i, j))
    trim(xyz, owner, grids[0].step)
    remove = ~largest(owner > 0)
    xyz[remove] = -1
    owner[remove] = 0
    uv[remove] = np.nan
    return xyz, owner, uv, origins
