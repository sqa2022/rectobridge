"""Extend a TIFXYZ segment with overlapping observations in the same scan."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from mates import correspond
from registration import Chart, OffsetChart, supported
from repair import read_mesh, write_mesh


def cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def raster(uv, points, parity):
    """Paint the donor on integer target coordinates. Retain only regular triangles."""
    shape = points.shape[:2]
    valid = points[:, :, 2] > 0
    i, j = np.nonzero(valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:])
    k = i * shape[1] + j
    w = shape[1]
    idx = np.vstack(
        [np.column_stack((k, k + w, k + w + 1)), np.column_stack((k, k + w + 1, k + 1))]
    )
    corners = uv.reshape(-1, 2)[idx]
    a, b, c = corners.transpose(1, 0, 2)
    u, v = b - a, c - a
    area = cross(u, v)
    ok = (area * parity > 0.45) & (area * parity < 1.9)
    ok &= (np.maximum((u * u).sum(1), (v * v).sum(1)) < 5) & (((v - u) ** 2).sum(1) < 3)
    corners = corners[ok]
    lo = np.ceil(corners.min(1) - 1e-7).astype(int)
    width = np.maximum(0, np.floor(corners.max(1) + 1e-7).astype(int) - lo + 1)
    count = width.prod(1)
    triangle = np.repeat(np.arange(len(lo)), count)
    offset = np.arange(len(triangle)) - (count.cumsum() - count)[triangle]
    j = width[triangle, 1]
    q = lo[triangle] + np.column_stack([offset // j, offset % j])
    d = q - a[ok][triangle]
    s = cross(d, v[ok][triangle]) / area[ok][triangle]
    t = cross(u[ok][triangle], d) / area[ok][triangle]
    weights = np.column_stack([1 - s - t, s, t])
    inside = weights.min(1) >= -1e-7
    values = points.reshape(-1, 3)[idx[ok][triangle[inside]]]
    xyz = np.einsum("ij,ijk->ik", weights[inside], values)
    return q[inside], xyz


def unique(q, values):
    """Shared edges can be painted twice. Discard conflicting 3D positions."""
    if not len(q):
        return q, values
    width = int(np.ptp(q[:, 1])) + 1
    key = q[:, 0] * width + q[:, 1]
    _, first, groups = np.unique(key, return_index=True, return_inverse=True)
    dist = np.linalg.norm(values - values[first][groups], axis=1)
    conflict = np.bincount(groups, weights=dist > 0.01) > 0
    pick = first[~conflict]
    return q[pick], values[pick]


def boundaries(a, b):
    """Oriented pairs of horizontally or vertically adjacent pixels."""
    for y, x in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        i, j = np.nonzero(a & np.roll(b, (-y, -x), axis=(0, 1)))
        inside = (
            (i + y >= 0) & (j + x >= 0) & (i + y < a.shape[0]) & (j + x < a.shape[1])
        )
        start = i[inside], j[inside]
        yield start, (start[0] + y, start[1] + x)


def filter_new(out, base, extra):
    """Keep new connected components with a supported join and bounded edge lengths."""
    bad = np.zeros_like(base)
    for p, q in boundaries(extra, base | extra):
        length = np.linalg.norm(out[p] - out[q], axis=1)
        bad[p] |= (length < 1) | (length > 3)
    extra = extra & ~bad
    parts, n = ndi.label(extra)
    contact = np.zeros_like(base)
    for p, _ in boundaries(extra, base):
        contact[p] = True
    count = np.bincount(parts.ravel(), minlength=n + 1)
    touch = np.bincount(parts[contact], minlength=n + 1)
    keep = (count >= 100) & (touch >= 12)
    return keep[parts] & extra


class Mismatch(ValueError):
    """Dense agreement can fail even when the sparse control points agree."""


def extend(a, b, c, *, offset_grid=False, collar=False):
    """Return the candidate, a donor mask and the location of the old top-left corner."""
    if collar:
        return project(a, b, c, 6, collar=True)
    if offset_grid:
        try:
            return project(a, b, c, 6)
        except Mismatch:
            # Both the offset map and its fallback must pass the same 3D checks.
            pass
    try:
        return project(a, b, c, 12)
    except Mismatch:
        # A narrow bend can fit between controls. Use the same tests on a finer chart.
        return project(a, b, c, 4)


def project(a, b, c, step, *, collar=False):
    x, y = c[:, :2].astype(float), c[:, 2:4].astype(float)
    if not supported(x):
        raise ValueError("Need a wider overlap")
    chart = (
        OffsetChart(x, y, b.shape[:2]) if step == 6 else Chart(x, y, b.shape[:2], step)
    )
    error = np.linalg.norm(chart(x) - y, axis=1)
    if np.percentile(error, 95) > 0.75:
        raise Mismatch("Ambiguous registration")
    valid = b[:, :, 2] > 0
    uv = np.zeros((*valid.shape, 2))
    uv[valid] = chart(np.argwhere(valid))
    q, values = unique(*raster(uv, b, np.sign(np.linalg.det(chart.rotation))))
    return attach(a, b.shape[:2], q, values, step, collar=collar)


def attach(a, shape, q, values, step, *, local=False, collar=False):
    """Admit a projected donor only after checking shared and new 3D edges."""
    if not len(q):
        raise ValueError("No regular donor cells")
    offset = -np.minimum(q.min(0), 0)
    size = np.maximum(q.max(0) + 1, a.shape[:2]) + offset
    if np.prod(size) > 4 * (np.prod(a.shape[:2]) + np.prod(shape)):
        raise ValueError("Irregular footprint")
    out = np.full((*size, 3), -1, np.float32)
    start = tuple(map(slice, offset, offset + a.shape[:2]))
    out[start] = a
    base = out[:, :, 2] > 0
    outer = ~ndi.binary_fill_holes(base)
    dst = tuple((q + offset).T)
    overlap = base[dst]
    discrepancy = np.linalg.norm(out[dst][overlap] - values[overlap], axis=1)
    if len(discrepancy) < 300:
        raise Mismatch("Disagreement on shared region")
    fresh = outer[dst]
    if np.percentile(discrepancy, 95) > 2:
        if not (local or collar) or (discrepancy <= 2).sum() < max(
            300, 0.5 * len(discrepancy)
        ):
            raise Mismatch("Disagreement on shared region")
        # A disagreement elsewhere on a large overlap must never become a
        # bridge. Require directly verified support behind every new seam.
        good = np.zeros_like(base)
        good[tuple((q[overlap][discrepancy <= 2] + offset).T)] = True
        support = ndi.minimum_filter(good | ~base, size=5)
        if collar:
            hits = ndi.convolve(
                good.astype("u1"), np.ones((5, 5), "u1"), mode="constant"
            )
            support &= hits >= 8
        near = ndi.maximum_filter(base, footprint=ndi.generate_binary_structure(2, 1))
        fresh &= (~near | support)[dst]
    # Never paint the same physical position twice along a returning fold.
    near, _ = cKDTree(a[a[:, :, 2] > 0]).query(values[fresh], distance_upper_bound=0.99)
    fresh[fresh] = ~np.isfinite(near)
    loc = tuple((q[fresh] + offset).T)
    out[loc] = values[fresh]
    keep = filter_new(out, base, (out[:, :, 2] > 0) & ~base)
    if not keep.any():
        raise ValueError("No connected extension")
    out[~(base | keep)] = -1
    # Preserve the rectangular domain of the original segment, even empty margins.
    lo = np.minimum(np.argwhere(keep).min(0), offset)
    hi = np.maximum(np.argwhere(keep).max(0) + 1, offset + a.shape[:2])
    clip = tuple(map(slice, lo, hi))
    return out[clip].copy(), keep[clip].copy(), offset - lo, step


def write(folder, xyz, added, offset, step, meta, ids, *, collar=False):
    from PIL import Image

    write_mesh(folder, xyz, meta)
    Image.fromarray(added.astype("u1") * 255).save(folder / "donor.png")
    info = {
        "base": ids[0],
        "donor": ids[1],
        "origin_rc": offset.tolist(),
        "donor_vertices": int(added.sum()),
        "control_step": step,
    }
    if step == 6:
        info["registration"] = "staggered"
        info["overlap_policy"] = "allow_local_collar" if collar else "global"
    (folder / "join.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    print(info)


def join(first, second, out, *, offset_grid=False, collar=False):
    a, ma = read_mesh(first)
    b, mb = read_mesh(second)
    for k in ("volume", "volume_id", "volpkg", "voxel_size"):
        if k in ma and k in mb and ma[k] != mb[k]:
            raise ValueError(f"Incompatible {k}")
    if max(*a.shape, *b.shape) > 1024:
        raise ValueError("Use patches up to 1024 nodes per side")
    c = correspond(a, b)
    joined = extend(a, b, c, offset_grid=offset_grid, collar=collar)
    write(out, *joined, ma, [first.name, second.name], collar=collar)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "donor", "out"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offset", action="store_true", help="Try staggered grids first")
    mode.add_argument(
        "--collar", action="store_true", help="Allow locally verified seams"
    )
    args = p.parse_args()
    join(args.base, args.donor, args.out, offset_grid=args.offset, collar=args.collar)
