"""Screen candidate vertices against registered triangle faces and sibling charts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from head_to_head import write_table
from repair import read_mesh, write_mesh
from turn_test import cm2
from winding import SCALE


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def distance2(p, a, b, c):
    """Squared Euclidean distances from points to corresponding closed triangles."""
    normal = np.cross(b - a, c - a)
    norm = dot(normal, normal)
    inside = norm > 0
    edge = np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        d, r = v - u, p - u
        inside &= dot(np.cross(d, r), normal) >= 0
        t = (dot(d, r) / dot(d, d).clip(1e-30)).clip(0, 1)
        delta = r - t[:, None] * d
        edge = np.minimum(edge, dot(delta, delta))
    return np.where(inside, dot(p - a, normal) ** 2 / norm.clip(1e-30), edge)


def triangles(mesh):
    """Use the same diagonal as the area calculation, including partial boundary faces."""
    a, d = mesh[:-1, :-1], mesh[1:, 1:]
    for b in (mesh[1:, :-1], mesh[:-1, 1:]):
        ok = (a[..., 2] > 0) & (b[..., 2] > 0) & (d[..., 2] > 0)
        yield a[ok].astype("f8"), b[ok].astype("f8"), d[ok].astype("f8")


def close(tree, mesh, best, limit, owners=None, skip=None):
    """Exact distances within limit. A centroid ball bounds every point of a face."""
    for a, b, c in triangles(mesh):
        center = (a + b + c) / 3
        radius = np.maximum.reduce(
            [np.linalg.norm(v - center, axis=1) for v in (a, b, c)]
        )
        for start in range(0, len(a), 32768):
            sl = slice(start, start + 32768)
            found = tree.query_ball_point(center[sl], radius[sl] + limit + 1e-8)
            sizes = np.fromiter(map(len, found), dtype=np.intp)
            if not sizes.any():
                continue
            i = np.concatenate(found[sizes > 0]).astype(np.intp)
            j = start + np.repeat(np.arange(len(found)), sizes)
            if owners is not None:
                keep = owners[i] != skip
                i, j = i[keep], j[keep]
            d = distance2(tree.data[i], a[j], b[j], c[j])
            np.minimum.at(best, i, d)


def screen(refs, charts, out):
    from brackets import contiguous
    from variable import cells

    with (charts / "charts.csv").open() as f:
        entries = list(csv.DictReader(f))
    out.mkdir(exist_ok=False, parents=True)
    meshes = [read_mesh(charts / e["file"], native=False)[0] for e in entries]
    masks = [g[..., 2] > 0 for g in meshes]
    owners = np.repeat(np.arange(len(meshes)), [m.sum() for m in masks])
    tree = cKDTree(np.concatenate([g[m] for g, m in zip(meshes, masks, strict=True)]))
    registered = np.full(tree.n, np.inf)
    other = np.full(tree.n, np.inf)
    for i in range(23, 60):
        mesh = read_mesh(refs / f"0139_w{i:03d}", native=False)[0]
        close(tree, mesh, registered, 8)
        print(i, int((registered <= 64).sum()), flush=True)
    for j, mesh in enumerate(meshes):
        close(tree, mesh, other, 8, owners, j)
    for j, (entry, g, mask) in enumerate(zip(entries, meshes, masks, strict=True)):
        a, b = registered[owners == j], other[owners == j]
        for radius in (4, 6, 8):
            keep = mask.copy()
            keep[mask] = a > radius**2
            entry[f"ref_clear{radius}"] = cm2(g, keep)
            keep[mask] &= b > radius**2
            entry[f"both_clear{radius}"] = cm2(g, keep)
        keep = contiguous(keep)
        entry.update(
            {
                "vertices8": int(keep.sum()),
                "quads8": int(cells(keep).sum()),
                "patch_cm2": cm2(g, keep),
            }
        )
        if keep.any():
            g[~keep] = -1
            write_mesh(out / ("clear-" + entry["file"]), g, scale=SCALE)
    write_table(out / "clearance.csv", entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("refs", type=Path)
    p.add_argument("charts", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    screen(args.refs, args.charts, args.out)
