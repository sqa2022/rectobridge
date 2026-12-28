"""Local residual field and tangential alignment for a winding seam."""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt as edt,
)
from scipy.ndimage import (
    gaussian_filter as smooth,
)
from scipy.ndimage import (
    gaussian_filter1d,
)
from windingjoin import patch as p
from windingjoin.geometry import compatible, match, sample


def displacement(a, rc, anchor, mm, compact):
    # Center a rigid orientation estimate on the selected meeting point.
    u = a[:, 2:4].astype(float)
    v = a[:, :2].astype(float)
    dr = (u - anchor[1]) * mm
    radius = np.linalg.norm(dr, axis=1)
    residual = (v - anchor[0]) - (u - anchor[1])
    choose = (radius < 14) & (np.linalg.norm(residual, axis=1) * mm < 4)
    if choose.sum() < 18:
        raise p.JoinRejected("Sparse local anchors")
    left = u[choose]
    right = v[choose]
    rigid_radius = 6.0 if compact else 4.0
    w = np.exp(-0.5 * (radius[choose] / rigid_radius) ** 2)
    mu = np.average(left, axis=0, weights=w)
    mv = np.average(right, axis=0, weights=w)
    m, _, n = np.linalg.svd(((left - mu).T * w) @ (right - mv))
    R = m @ n
    if np.linalg.det(R) < 0 or np.trace(R) < 1.6:
        R = np.eye(2)
    fit = (rc - mu) @ R + mv
    dif = right - ((left - mu) @ R + mv)
    # Scatter anchor residuals onto the output plane and normalise locally.
    rows, cols = rc.shape[:2]
    local = np.rint(left - rc[0, 0]).astype(int)
    use = (
        (local[:, 0] >= 0)
        & (local[:, 1] >= 0)
        & (local[:, 0] < rows)
        & (local[:, 1] < cols)
        & (np.linalg.norm(dif, axis=1) * mm < 3.1)
    )
    i, j = local[use].T
    if len(i) < 14:
        raise p.JoinRejected("Empty local support")
    obs = np.zeros((rows, cols, 3))
    np.add.at(obs, (i, j), np.column_stack((np.ones(len(i)), dif[use])))
    agg = smooth(obs, (0.28 / mm, 0.28 / mm, 0))
    reliable = agg[..., 0] > 0.025
    if not reliable.any():
        raise p.JoinRejected("Thin local support")
    dist, index = edt(~reliable, return_indices=True)
    near = agg[tuple(index)]
    adjust = near[..., 1:] / near[..., :1]
    field = smooth(adjust, (0.24 / mm, 0.24 / mm, 0))
    reach = 3.0 if compact else 7.0
    mapped = fit + field * np.exp(-((dist[..., None] * mm / reach) ** 2))
    # Use the mean horizontal location only to steer the cut.
    knot = obs[..., 0].sum(axis=1) > 0
    axis = np.divide(
        (obs[..., 0] * rc[..., 1]).sum(axis=1), np.maximum(1, obs[..., 0].sum(axis=1))
    )
    axis = gaussian_filter1d(
        np.interp(np.arange(rows), np.flatnonzero(knot), axis[knot]), 0.45 / mm
    )
    return mapped, axis, edt(~knot) * mm <= 0.5


def mapped_xyz(right, coords):
    return (
        sample(right, coords.reshape(-1, 2)).reshape((*coords.shape[:2], 3)).astype("f")
    )


def snap(ll, right, uv, step, compact):
    rr = mapped_xyz(right, uv)
    ok = np.isfinite(ll + rr).all(-1)
    gap = ll - rr
    good = ok & (np.linalg.norm(gap, axis=2) < 1.15 * step)
    full = good.copy()
    full[[0, -1]] = False
    full[:, [0, -1]] = False
    full[1:-1, 1:-1] &= ok[1:-1, :-2] & ok[1:-1, 2:] & ok[2:, 1:-1] & ok[:-2, 1:-1]
    i, j = np.nonzero(full)
    if len(i) < 8:
        raise p.JoinRejected("No contact")
    row = (rr[i + 1, j] - rr[i - 1, j]) * 0.5
    col = (rr[i, j + 1] - rr[i, j - 1]) * 0.5
    J = np.stack((row, col), -1)
    H = J.transpose(0, 2, 1)
    proj = np.linalg.solve(
        H @ J + np.eye(2) * (0.06 * step) ** 2, (H @ gap[i, j, :, None])
    )[..., 0]
    field = np.zeros_like(uv)
    dy = uv[i + 1, j] - uv[i - 1, j]
    dx = uv[i, j + 1] - uv[i, j - 1]
    field[i, j] = 0.5 * (proj[:, 0:1] * dy + proj[:, 1:] * dx)
    amp = np.linalg.norm(field, axis=2, keepdims=True)
    field /= np.maximum(1, amp / 0.76)
    if compact:
        # At a torn edge, missing neighbours should not vote for zero motion.
        weights = smooth(full.astype(float), 1.25)
        return uv + smooth(field, (1.25, 1.25, 0)) / np.maximum(
            weights[..., None], 0.08
        )
    return uv + smooth(field, (0.73, 0.73, 0))


def attempt(left, right, row, a=None):
    """Try a wide continuation first, then a locally supported correction."""
    compatible(left, right)
    if not 0 <= row < right.ok.shape[0] or left.mm < 0.05:
        raise ValueError("Expected a supported node pitch and right-hand row")
    if a is None:
        a = match(left, right)
    center = p.robust_center(a, row, left.mm)
    try:
        return build(left, right, center, a, compact=False)
    except p.JoinRejected:
        return build(left, right, center, a, compact=True)


def build(left, right, center, a, compact):
    mm = left.mm
    step = left.step
    i, j = np.rint(center[1]).astype(int)
    h, w = round(9 / mm), round(21 / mm)
    rc = np.stack(np.mgrid[i - h : i + h + 1, j - w : j + w + 1], -1).astype("d")
    uv, axis, support = displacement(a, rc, center, mm, compact)
    y, x = rc.astype(int).transpose(2, 0, 1)
    ok = (y >= 0) & (x >= 0) & (y < left.ok.shape[0]) & (x < left.ok.shape[1])
    ll = np.full((*y.shape, 3), np.nan, "f")
    ll[ok] = left.xyz[y[ok], x[ok]]
    for _ in range(2 if compact else 1):
        uv = snap(ll, right, uv, step, compact)
    rr = mapped_xyz(right, uv)
    dy, dx = np.gradient(uv, axis=(0, 1))
    det = dy[..., 0] * dx[..., 1] - dy[..., 1] * dx[..., 0]
    rr[(det < 0.63) | (det > 1.53) | (np.linalg.norm(dy, axis=2) > 1.55)] = np.nan
    path, same, gap, normal = p.crossing(ll, rr, axis, rc, step, support)
    same &= normal < 0.10
    owner = np.where(np.arange(x.shape[1])[None] <= path[:, None], 1, 2).astype("u1")
    owner[
        ((owner == 1) & ~np.isfinite(ll[..., 0]))
        | ((owner == 2) & ~np.isfinite(rr[..., 0]))
    ] = 0
    p.clean(ll, rr, owner, same, step)
    p.keep_component(owner, (h, w))
    cuts = p.switches(owner)
    rows = cuts[1].any(axis=1)
    anchored = rows & (np.abs(np.arange(len(rows)) - h) * mm <= 1)
    if not anchored.any():
        raise p.JoinRejected("Distance")
    if rows.mean() < 0.25:
        raise p.JoinRejected("Rows")
    if min((owner == k).mean() for k in (1, 2)) < 0.10:
        raise p.JoinRejected("Proportion")
    hit = np.zeros_like(owner, dtype=bool)
    for (u, v), r in zip(p.neighbors(), cuts, strict=True):
        hit[u] |= r
        hit[v] |= r
    if not same[hit].all():
        raise RuntimeError("Unexpected unsupported switch")
    xyz = np.where((owner == 1)[..., None], ll, rr)
    xyz[owner == 0] = np.nan
    return (
        xyz,
        owner,
        rc,
        uv,
        path,
        [
            int((owner > 0).sum()),
            int(rows.sum()),
            int(sum(s.sum() for s in cuts)),
            float(gap[hit].max()),
            float(normal[hit].max()),
            float(np.median(gap[hit])),
        ],
    )
