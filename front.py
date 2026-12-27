"""Recover a patch from a mask of approved cells and an area to trace."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.sparse import diags, eye, kron, vstack
from scipy.sparse.linalg import spsolve

from march import DIST, offsets, profiles, unit
from relax import links


def bend(points, known):
    """Thin plate continuation with free boundaries, exact on known cells."""
    height, width = known.shape

    def diff(n):
        return diags([-1.0, 1.0], (0, 1), shape=(n - 1, n))

    dx, dy = diff(width), diff(height)
    constraints = vstack(
        (
            kron(eye(height), diff(width - 1) @ dx),
            kron(diff(height - 1) @ dy, eye(width)),
            kron(dy, dx) * np.sqrt(2.0),
        ),
        format="csr",
    )
    ids = known.ravel()
    free = constraints[:, ~ids]
    right = constraints[:, ids] @ points[known]
    result = points.copy()
    result[~known] = spsolve((free.T @ free).tocsc(), -free.T @ right)
    return result


def local_frame(grid, valid, y, x, width=1.45):
    """Fit a moving plane to earlier fronts. Keep its angular part and grid pitch."""
    stencil = np.mgrid[-4:5, -4:5].reshape(2, -1).T
    row, col = y[:, None] + stencil[:, 0], x[:, None] + stencil[:, 1]
    inside = (row >= 0) & (row < len(grid)) & (col >= 0) & (col < grid.shape[1])
    row[~inside] = col[~inside] = 0
    w = inside * valid[row, col] * np.exp(-(stencil**2).sum(1) / (2 * width**2))
    w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
    coords = grid[row, col]
    anchor = np.einsum("ij,ijk->ik", w, coords)
    centre = w @ stencil
    offsets = stencil - centre[:, None]
    design = (offsets * w[:, :, None]).transpose(0, 2, 1)
    reg = 0.001 * np.eye(2)
    frame = np.linalg.solve(design @ offsets + reg, design @ (coords - anchor[:, None]))
    a, s, b = np.linalg.svd(frame, full_matrices=False)
    return (
        anchor.astype(np.float32),
        centre.astype(np.float32),
        (a @ b).astype(np.float32),
        s,
    )


def advance(scan, anchor, u, v, distance, weights, snap=0.4):
    """Propagate by a physical step using CT observations around the fitted plane."""
    a = profiles(scan, anchor, u, v)
    y = offsets(weights, a)
    dz = snap * y[:, 0] + (y[:, 2] - y[:, 0]) * distance / DIST
    dz = np.clip(dz, -distance * 0.55, distance * 0.55)
    along = np.sqrt(np.maximum(distance**2 - dz**2, 0))
    return anchor + u * along[:, None] + np.cross(u, v) * dz[:, None]


def spread(
    scan, points, known, area, pitch, weights, width=1.45, snap=0.4, step=advance
):
    grid = np.where(known[..., None], points, 0).astype(np.float32)
    valid = known.copy()
    # Do not seed a wave from an approved island disconnected from the request.
    regions, _ = label(known | area)
    active = np.unique(regions[area])
    if not np.isin(active, regions[known]).all():
        raise ValueError("Every target component must touch approved cells")
    seeds = known & np.isin(regions, active)
    arrival = np.floor(distance_transform_edt(~seeds)).astype(int)
    pending = area.copy()
    d = 0
    while pending.any():
        d += 1
        y, x = np.where(pending & (arrival <= d))
        anchor, centre, frame, s = local_frame(grid, valid, y, x, width)
        ready = s[:, 1] > pitch * 0.08
        if not ready.any():
            if d < arrival[pending].max():
                continue
            # Where opposing fronts meet, their tangents can cancel in a
            # wide fit. Try immediate neighbours before rejecting the rim.
            for radius in (1.0, 2.8):
                anchor, centre, frame, s = local_frame(grid, valid, y, x, width=radius)
                ready = s[:, 1] > pitch * 0.08
                if ready.any():
                    break
            else:
                # At a pinched seam the tangent may be undefined. Only
                # interpolate cells with support on both axes of the grid.
                if not (valid & area).any():
                    raise ValueError(
                        "Need a wider traced boundary to estimate a tangent plane"
                    )
                pad = np.pad(valid, 1)
                rows = pad[y, x + 1] | pad[y + 2, x + 1]
                cols = pad[y + 1, x] | pad[y + 1, x + 2]
                fit = rows & cols
                if not fit.any():
                    raise ValueError("No two-dimensional support for remaining cells")
                y, x = y[fit], x[fit]
                grid[y, x] = anchor[fit]
                valid[y, x] = True
                pending[y, x] = False
                continue
        y, x = y[ready], x[ready]
        anchor, centre, frame = anchor[ready], centre[ready], frame[ready]
        delta = -np.einsum("ij,ijk->ik", centre, frame)
        u = unit(delta)
        v = np.cross(unit(np.cross(frame[:, 0], frame[:, 1])), u)
        distance = np.linalg.norm(delta, axis=1) * pitch
        grid[y, x] = step(scan, anchor, u, v, distance, weights, snap)
        valid[y, x] = True
        pending[y, x] = False
    grid[~valid] = -1
    return grid


def angles(grid, valid):
    def tangent(axis):
        e = np.diff(grid, axis=axis)
        good = np.diff(valid.astype(int), axis=axis) == 0
        good &= np.take(valid, np.arange(valid.shape[axis] - 1), axis=axis)
        e[~good] = 0
        a = np.moveaxis(e, axis, 0)
        t = np.zeros_like(grid)
        tt = np.moveaxis(t, axis, 0)
        tt[1:] += a
        tt[:-1] += a
        return gaussian_filter(t, (0.95, 0.95, 0))

    return unit(np.cross(tangent(1), tangent(0))).reshape(-1, 3)


def reconcile(scan, points, known, area, weights, rounds=3, screen=0.02):
    valid = known | area
    free = area.ravel()
    a, b, d = links(valid.shape)
    keep = (free[a] | free[b]) & valid.ravel()[a] & valid.ravel()[b]
    a, b = a[keep], b[keep]
    d = d[keep]
    count = np.bincount(np.r_[a, b], minlength=valid.size)
    lap = d.T @ d
    system = (lap + diags(screen * count))[free][:, free].tocsc()
    current = points.copy()
    flat = current.reshape(-1, 3)

    def read(p, u, v):
        out = np.empty((len(p), 3), np.float32)
        for start in range(0, len(p), 4096):
            ids = slice(start, start + 4096)
            out[ids] = offsets(weights, profiles(scan, p[ids], u[ids], v[ids]))
        return out

    for i in range(rounds):
        normal = angles(current, valid)
        diff = flat[b] - flat[a]
        u = unit(diff)
        v = unit(np.cross(normal[a] + normal[b], u))
        left = read(flat[a], u, v)
        right = read(flat[b], -u, -v)
        length = np.linalg.norm(diff, axis=1)
        slope = ((left[:, 2] - left[:, 0]) - (right[:, 2] - right[:, 0])) / (2 * DIST)
        dz = np.minimum(length, DIST * 1.25) * slope
        value = np.bincount(
            np.r_[a, b], np.r_[left[:, 0], right[:, 0]], minlength=valid.size
        )
        rhs = d.T @ dz + screen * value
        update = spsolve(system, rhs[free])
        flat[free] += (0.95 * np.clip(update, -3.0, 3.0))[:, None] * normal[free]
    return current
