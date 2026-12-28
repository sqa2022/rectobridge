"""Realign a sheet in place in its UV frame, with explicit evidence at every vertex."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from mates import table
from radial import area_cm2
from radial_agreement import voluta
from sheet_field import Field


def tangents(q, valid, axis):
    a = np.zeros_like(q)
    lo, hi = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
    if axis == 1:
        lo, hi = lo[::-1], hi[::-1]
    d = (q[hi] - q[lo]) * (valid[hi] & valid[lo])[..., None]
    a[lo] += d
    a[hi] += d
    return a


def normals(q):
    good = q[..., 2] > 0
    n = np.cross(tangents(q, good, 1), tangents(q, good, 0))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-5)
    return n


def offset(field, q, normal):
    """Mean shift inside a single local ridge, with no extrapolation across blank profiles."""
    ok = q[..., 2] > 0
    raw = field.sample(q[ok], normal[ok], half=4, step=2).astype("f") / 255
    x = np.arange(-8, 9, 2, dtype="f")
    weights = raw * np.exp(-(x**2) / 25)
    mass = weights.sum(1)
    centre = (weights * x).sum(1) / np.maximum(0.01, mass)
    trust = np.minimum(1, mass) * np.minimum(1, raw[:, 3:6].max(1) * 2)
    data = np.zeros((*ok.shape, 2), "f")
    data[ok] = np.stack((trust * centre, trust), 1)
    a, b = gaussian_filter(data, (0.82, 0.82, 0)).transpose(2, 0, 1)
    d = (data[..., 0] + a) * 1.45 / (0.2 + data[..., 1] + b)
    d[~ok | (b < 0.15)] = 0
    return np.clip(d, -3, 3)


def safe_shift(mesh, normal, shift):
    """Restore fragile faces until every oriented area retains at least a quarter.

    Revisit the incident cells of every restored point, including points that were
    shared with a safe face. Unmoved faces are invariant by construction.
    """
    y, x = np.nonzero(cells(mesh))
    w = mesh.shape[1]
    start = y * w + x
    points = mesh.reshape(-1, 3)
    direction = normal.reshape(-1, 3)
    distance = shift.flatten()
    while start.size:
        a = points[start]
        u = points[start + w + 1] - a

        def at(ids):
            return points[ids] + direction[ids] * distance[ids, None]

        b = at(start)
        v = at(start + w + 1) - b
        unsafe = np.zeros(len(a), bool)
        for add in (1, w):
            old = np.cross(u, points[start + add] - a)
            new = np.cross(v, at(start + add) - b)
            area2 = np.einsum("ij,ij->i", old, old)
            unsafe |= np.einsum("ij,ij->i", old, new) < 0.25 * area2
            moved = (
                (distance[start] != 0)
                | (distance[start + w + 1] != 0)
                | (distance[start + add] != 0)
            )
            unsafe |= (area2 == 0) & moved
        if not unsafe.any():
            break
        bad = start[unsafe]
        dist = distance.reshape(shift.shape)
        mask = np.zeros_like(shift, bool)
        for k in (0, 1, w, w + 1):
            mask.flat[bad + k] = True
        mask &= dist != 0
        if not mask.any():
            raise ValueError("Invalid source face")
        dist[mask] = 0
        affect = mask[:-1, :-1] | mask[:-1, 1:] | mask[1:, :-1] | mask[1:, 1:]
        y, x = np.nonzero(affect & cells(mesh))
        start = y * w + x
    return distance.reshape(shift.shape)


def fit(field, g, beta=None):
    n = normals(g)
    if beta is None:
        shift = offset(field, g, n)
    else:
        from profile_fit import adjust

        shift = adjust(field, g, n, beta)
        shift = safe_shift(g, n, shift)
    return g + shift[..., None] * n, shift


def cells(q):
    a = q[..., 2] > 0
    return a[:-1, :-1] & a[:-1, 1:] & a[1:, :-1] & a[1:, 1:]


def probes(q, ok):
    a, b, c, d = (v[ok] for v in (q[:-1, :-1], q[:-1, 1:], q[1:, :-1], q[1:, 1:]))
    n = np.cross(d - a, c - b)
    n /= np.maximum(1e-6, np.linalg.norm(n, axis=1, keepdims=True))
    return (a + b + c + d) * 0.25, n


def assess(field, g, which):
    q, n = probes(g, which)
    s = field.sample(q, n, half=1, step=8)
    return {
        "centres": int((s[:, 1] >= 128).sum()),
        "value": int(s[:, 1].sum()),
        "flanks": int((s[:, ::2] >= 128).sum()),
    }


def one(field, root, i, out, beta=None):
    g = voluta(root, i, False)
    proposed, d = fit(field, g, beta)
    return record(i, g, proposed, d, field, out)


def record(i, g, proposed, d, field, out):
    valid = cells(g)
    before = assess(field, g, valid)
    after = assess(field, proposed, valid)
    info = {
        "turn": i,
        "vertices": int((g[..., 2] > 0).sum()),
        "quads": int(valid.sum()),
        "cm2": area_cm2(g),
        "fitted_cm2": area_cm2(proposed),
        "max_shift": float(abs(d).max()),
    }
    for prefix, values in [("old", before), ("new", after)]:
        info.update({prefix + "_" + k: v for k, v in values.items()})
    if out:
        with (out / f"t{i:03}.npy").open("xb") as f:
            np.save(f, d)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["field", "lib", "turns", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=118)
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    beta = np.load(args.profile) if args.profile else None
    f = Field(args.field, args.lib)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(args.first, args.last + 1):
        r = one(f, args.turns, i, args.out, beta)
        rows.append(r)
        print(
            i,
            r["quads"],
            r["old_centres"],
            r["new_centres"],
            round(r["fitted_cm2"], 2),
            flush=True,
        )
    table(args.out / "turns.csv", rows)


if __name__ == "__main__":
    main()
