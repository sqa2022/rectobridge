"""Render matched raw CT textures on radial, registered and VOLUTA meshes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gap_views import Local
from prepare import Volume
from radial import sheets
from radial_agreement import voluta
from review import contrast
from turn_render import section, texture
from turn_test import reference

# Scan chart, local vertex, texture half-width, XY half-width, comparison mesh.
WINDOWS = [
    (37, 492, 137, 32, 180, "T046"),
    (101, 221, 270, 41, 80, "W058"),
    (67, 230, 165, 38, 88, "W056"),
    (87, 228, 412, 34, 96, "W059"),
    (453, 240, 139, 28, 164, "T043"),
    (38, 482, 149, 21, 164, "T047"),
    (241, 420, 149, 18, 148, "W036"),
    (478, 165, 147, 20, 148, "W037"),
]


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def project(points, directions, g, limit=14):
    """Closest intersection on a short radial line, either side of each centre."""
    low, high = points.min(0) - limit, points.max(0) + limit
    a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
    q = (a, b, c, d)
    keep = np.logical_and.reduce([v[..., 2] > 0 for v in q])
    keep &= (np.maximum.reduce(q) >= low).all(2) & (np.minimum.reduce(q) <= high).all(2)
    a, b, c, d = (v[keep].astype("f8") for v in q)
    tree = cKDTree(points)
    best = np.full(len(points), np.inf)
    for m in (b, c):
        centre = (a + d + m) / 3
        radius = np.maximum.reduce(
            [np.linalg.norm(p - centre, axis=1) for p in (a, d, m)]
        )
        near = tree.query_ball_point(centre, radius + limit)
        lengths = np.fromiter(map(len, near), int)
        if not lengths.any():
            continue
        i = np.concatenate(near[lengths > 0]).astype(int)
        j = np.repeat(np.arange(len(a)), lengths)
        # Moller-Trumbore on triangles culled by the centre bound.
        edge1, edge2 = (m - a)[j], (d - a)[j]
        u = np.cross(directions[i], edge2)
        det = dot(edge1, u)
        delta = points[i] - a[j]
        v = np.cross(delta, edge1)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = dot(delta, u) / det
            y = dot(directions[i], v) / det
            t = dot(edge2, v) / det
        ok = (
            (x >= -1e-8)
            & (y >= -1e-8)
            & (x + y <= 1 + 1e-8)
            & (abs(t) <= limit)
            & (abs(det) > 1e-10)
        )
        hits = i[ok]
        offsets = t[ok]
        # Store a stable single hit on a folded comparison surface.
        order = np.lexsort((abs(offsets), hits))
        _, k = np.unique(hits[order], return_index=True)
        idx = order[k]
        ids = hits[idx]
        best[ids] = np.where(
            abs(offsets[idx]) < abs(best[ids]), offsets[idx], best[ids]
        )
    return best


def render(source, mesh, grid, ct, dest, case):
    j, y, x, r, size, name = case
    crop = mesh[y - r : y + r + 1, x - r : x + r + 1].copy()
    if not (crop[..., 2] > 0).all():
        raise ValueError(f"Chart {j} has a hole")
    p = crop.reshape(-1, 3).astype("f8")
    direction = p - [grid.cx, grid.cy, 0]
    direction[:, 2] = 0
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    t = project(p, direction, source)
    mask = np.isfinite(t).reshape(crop.shape[:2])
    compare = (
        (p + direction * np.where(np.isfinite(t), t, 0)[:, None])
        .reshape(crop.shape)
        .astype("f4")
    )
    sampling = 10
    original, ok = texture(ct, crop, np.ones_like(mask), sampling)
    alt, found = texture(ct, compare, mask, sampling)
    # Use an identical transfer function for both textures.
    values = np.hstack([original[ok], alt[found]])
    lo, hi = np.percentile(values, [1, 99])

    def normalize(a, valid):
        im = np.clip((a - lo) * 255 / max(hi - lo, 1), 0, 255).astype("u1")
        im[~valid] = 0
        return im

    center = np.rint(crop[r, r]).astype(int)
    lower = center - [size, size, 8]
    stop = center + [size + 1, size + 1, 9]
    with ThreadPoolExecutor(4) as workers:
        stack = Volume.crop(ct, lower, stop, workers)
    data = {
        "ours": normalize(original, ok),
        "other": normalize(alt, found),
        "xy": contrast(stack),
        "lower": lower,
        "center": center,
        "offsets": t.reshape(mask.shape),
    }
    for z in range(17):
        depth = lower[2] + z
        for prefix, field in [("ours", mesh), ("other", source)]:
            lines = section(field, depth, lower[:2])
            inside = ((lines.max(1) >= 0) & (lines.min(1) <= 2 * size)).all(1)
            data[f"{prefix}{z}"] = lines[inside]
    np.savez_compressed(dest / f"view-{j}.npz", **data)
    print(
        j,
        name,
        int(mask.sum()),
        t.size,
        int((abs(t) <= 3).sum()),
        center.tolist(),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "refs", "turns", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ct = Local(args.cache, args.fetch)
    cases = {c[0]: c for c in WINDOWS}
    for j, (grid, _, patch) in enumerate(sheets(args.archive)):
        if j not in cases:
            continue
        case = cases[j]
        target = case[-1]
        if target.startswith("W"):
            source = reference(args.refs, "0139_w" + target[1:])
        else:
            source = voluta(args.turns, int(target[1:]), False)
        render(source, patch.xyz(grid), grid, ct, args.out, case)


if __name__ == "__main__":
    main()
