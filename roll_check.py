"""Test the angular bridges against unused midpoint rays and separate t2 registrations."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np

from mates import table
from radial import decode, sheets
from radial_audit import Distances, refs
from radial_scan import MANIFEST, blocks
from roll import agreement, matches, merge, paths, rims


def midpoints(grid, z, r):
    angle = -np.pi / grid.angles
    return np.column_stack(
        [
            grid.cx + r * np.sin(angle),
            grid.cy + r * np.cos(angle),
            grid.first_z + z * grid.dz,
        ]
    )


def positions(items):
    grid = items[0][0]
    links = list(matches(*rims(items, 0)))
    keep = {(a, b) for seq in paths(links) for a, b in itertools.pairwise(seq)}
    for a, b, _ in links:
        if (a.key, b.key) not in keep:
            continue
        ok = agreement(a.profile, b.profile)
        z = np.flatnonzero(ok & (np.r_[False, ok[:-1]] | np.r_[ok[1:], False]))
        l, r = a.profile[z, 0], b.profile[z, 0]
        theta = 2 * np.pi / grid.angles
        x = grid.cx - l * np.sin(theta)
        y = grid.cy + l * np.cos(theta)
        depth = grid.first_z + z * grid.dz
        u = np.column_stack([x, y, depth])
        v = np.column_stack([np.full(len(z), grid.cx), grid.cy + r, depth])
        yield a.key, b.key, u, v, midpoints(grid, z, (l + r) * 0.5)


def lookup(cache, p):
    data = blocks(MANIFEST)
    xyz = np.rint(p).astype(int)
    keys, in_block = divmod(xyz[:, ::-1], 192)
    chunks, ids = np.unique(keys, axis=0, return_inverse=True)
    results = np.full(len(p), -1, int)
    for i, key in enumerate(chunks):
        if tuple(key) not in data:
            continue
        path = cache / "_".join(map(str, key))
        if hashlib.sha256(path.read_bytes()).hexdigest() != data[tuple(key)][1]:
            raise ValueError("M7 block differs from survey")
        results[ids == i] = decode(path)[tuple(in_block[ids == i].T)] > 0
    return results


def nearest(points, library, folder):
    with Distances(library, points, limit=8) as dist:
        for i, g in refs(folder):
            dist.update(g, i)
    return dist.d2, dist.nearest


def check(archive, cache, folder, library, out):
    items = list(sheets(archive))
    edges = list(positions(items))
    left, right, mid = [np.vstack([e[i] for e in edges]) for i in (2, 3, 4)]
    # Offset controls on the same unqueried ray, twelve native voxels either side.
    delta = mid[:, :2] - [items[0][0].cx, items[0][0].cy]
    unit = np.column_stack(
        [delta / np.linalg.norm(delta, axis=1, keepdims=True), np.zeros(len(delta))]
    )
    mask = lookup(cache, np.vstack([mid + i * unit for i in (0, -12, 12)])).reshape(
        3, -1
    )
    d, k = nearest(np.vstack([left, right, mid]), library, folder)
    d = d.reshape(3, -1)
    k = k.reshape(3, -1)
    rows = []
    i = 0
    for a, b, u, v, _ in edges:
        s = slice(i, i + len(u))
        avail = (mask[:, s] >= 0).all(0)
        match = (d[:2, s] <= 9).all(0)
        same = k[0, s] == k[1, s]
        rows.append(
            {
                "left": a,
                "right": b,
                "n": len(u),
                "length95": np.percentile(np.linalg.norm(u - v, axis=1), 95),
                "probes": int(avail.sum()),
                "center": int(mask[0, s][avail].sum()),
                "inward": int(mask[1, s][avail].sum()),
                "outward": int(mask[2, s][avail].sum()),
                "both3": int(match.sum()),
                "same3": int((match & same).sum()),
                "mid3": int((d[2, s] <= 9).sum()),
                "mid6": int((d[2, s] <= 36).sum()),
            }
        )
        i += len(u)
    table(out, rows)
    print(
        {
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k not in ("left", "right", "length95")
        },
        flush=True,
    )


def whole(archive, folder, library, out):
    items = list(sheets(archive))
    g = items[0][0]
    patches = []
    from radial import area_cm2

    for seq in paths(matches(*rims(items, 0))):
        for p, ids in merge(items, seq):
            patches.append((area_cm2(p.xyz(g), g.voxel_um), p, ids))
    rows = []
    for a, p, ids in sorted(patches, key=lambda t: -t[0])[:5]:
        xyz = p.xyz(g)
        i, j = np.nonzero(xyz[..., 2] > 0)
        d, w = nearest(xyz[i, j], library, folder)
        number = (j + p.column) // g.angles - p.column // g.angles
        for t, k in enumerate(ids):
            subset = number == t
            match = subset & (d <= 9)
            counts = np.bincount(w[match], minlength=60)
            rows.append(
                {
                    "strip": ids[0],
                    "part": k,
                    "vertices": int(subset.sum()),
                    "near3": int(match.sum()),
                    "near6": int((subset & (d <= 36)).sum()),
                    "dominant": int(counts.argmax()),
                    "dominant_hits": int(counts.max()),
                }
            )
        print(
            round(a, 2),
            len(d),
            float((d <= 9).mean()),
            float((d <= 36).mean()),
            flush=True,
        )
    table(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "cache", "refs", "library", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--whole", action="store_true")
    a = p.parse_args()
    if a.whole:
        whole(a.archive, a.refs, a.library, a.out)
    else:
        check(a.archive, a.cache, a.refs, a.library, a.out)
