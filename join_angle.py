"""Measure how rapidly registered CT changes along and across a proposed join."""

import argparse
from pathlib import Path

import numpy as np

from join_scan import crop, fetch, keys, sample
from join_sites import spacing
from selvage import unit

SHIFTS = np.array([0, -25, 25, -50, 50, -100, 100, -150, 150])
N = len(SHIFTS)
BEFORE, ACROSS, AFTER, CLOSEST = 0, N, 2 * N, 2 * N + 1


def geometry(sites):
    p = sites["xyz"]
    q = p.mean(1)
    d = p[:, 1] - p[:, 0]
    edge = unit(d[:, 1])
    end = unit(d[:, 2])
    normal = unit(np.cross(q[:, 1] - q[:, 0], d[:, 0] + d[:, 1]))
    second = unit(np.cross(q[:, 3] - q[:, 2], d[:, 2] + d[:, 3]))
    return q, edge, normal, end, second


def ranges(sites):
    q, _, n, _, _ = geometry(sites)
    shift = np.abs(n) * max(SHIFTS) / spacing(str(sites["scan"]))
    alt = sites["alt"]
    low = np.minimum.reduce([q[:, 0], q[:, 1] - shift, q[:, 2] - shift, q[:, 3], alt])
    high = np.maximum.reduce([q[:, 0], q[:, 1] + shift, q[:, 2] + shift, q[:, 3], alt])
    # Unit vectors, at most 4 depth + 2 sideways + 1 finite difference.
    return (np.floor(low - 7).astype(int), np.ceil(high + 7).astype(int))


def paths(q, edge, n, end, m, alt, microns):
    disp = SHIFTS[:, None] * n / microns
    start = np.repeat(q[[0, 1, 2, 1]], [N, N, 1, 1], axis=0)
    stop = np.vstack([q[1] + disp, q[2] + disp, q[3], alt])
    normals = np.repeat([n, m, n], [2 * N, 1, 1], axis=0)
    edges = np.repeat([edge, end, edge], [2 * N, 1, 1], axis=0)
    return start, stop, normals, edges


def angles(volume, origin, start, stop, normals, edges):
    direction = unit(stop - start)
    line = np.linspace(start, stop, 13, axis=1)
    base = (
        line[:, :, None, None, :]
        + normals[:, None, None, None, :] * np.arange(-4, 5)[:, None]
    )
    coords = base + edges[:, None, None, None, :] * np.array([-2, 0, 2])[:, None, None]
    valid = np.all(
        [np.linalg.norm(a, axis=1) > 0.999 for a in (normals, edges, direction)], axis=0
    )

    def energy(v):
        diff = v[:, None, None, None, :]
        a = sample(volume, coords + diff, origin)
        b = sample(volume, coords - diff, origin)
        valid[:] &= (np.minimum(a, b) > 0).all(axis=(1, 2, 3))
        return np.mean((a - b) ** 2, axis=(1, 2, 3), dtype=float)

    along = energy(direction)
    across = energy(normals)
    valid &= (along + across) > 0
    theta = np.degrees(np.arctan2(np.sqrt(along), np.sqrt(across)))
    return np.where(valid, theta, np.nan)


def analyse(sites, cache):
    scan = str(sites["scan"])
    a = spacing(scan)
    frame = geometry(sites)
    low, high = ranges(sites)
    out = np.full((len(low), CLOSEST + 1), np.nan)
    for i in np.lexsort((low[:, 0] // 128, low[:, 1] // 128, low[:, 2] // 128)):
        vol = crop(cache, scan, low[i], high[i])
        parts = paths(*(v[i] for v in frame), sites["alt"][i], a)
        out[i] = angles(vol, low[i], *parts)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sites", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-gib", type=float, default=5)
    a = p.parse_args()
    with np.load(a.sites) as f:
        sites = dict(f)
    blocks = keys(*ranges(sites))
    scan = str(sites["scan"])
    print(scan, len(blocks), "blocks")
    if a.download:
        fetch(a.cache, scan, blocks, a.workers, a.max_gib)
    with a.out.open("xb") as out:
        np.save(out, analyse(sites, a.cache))


if __name__ == "__main__":
    main()
