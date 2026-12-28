"""Inspect edges on the two longest assemblies against mask and t2 controls."""

import argparse
from pathlib import Path

import numpy as np

from height_check import probes, summarize
from mates import table
from radial import sheets
from radial_scan import GRID, MANIFEST, blocks
from roll_check import nearest


def locate(p, y, x):
    t = (p.column + x) * (2 * np.pi / GRID.angles)
    r = p.radius[y, x] / 8
    z = GRID.first_z + (p.row + y) * GRID.dz
    return np.column_stack((GRID.cx + r * np.sin(t), GRID.cy + r * np.cos(t), z))


def edges(p, owner):
    for axis in (0, 1):
        r = p.radius.swapaxes(0, axis)
        s = owner.swapaxes(0, axis)
        live = (r[1:] > 0) & (r[:-1] > 0)
        face = live[:, :-1] & live[:, 1:]
        live.fill(False)
        live[:, :-1] |= face
        live[:, 1:] |= face
        new = (s[:-1] == 0) | (s[1:] == 0)
        seam = s[:-1] != s[1:]
        for name, mask in (
            ("chart", live & ~new & seam),
            ("added", live & new),
            ("interior", live & ~new & ~seam),
        ):
            idx = np.flatnonzero(mask)
            if name == "interior":
                idx = idx[::128]
            if not len(idx):
                continue
            y, x = np.unravel_index(idx, mask.shape)
            if axis:
                y, x = x, y
            u = locate(p, y, x)
            v = locate(p, y + 1 - axis, x + axis)
            yield name, "angle" if axis else "z", u, v


def midpoints(u, v):
    a, b = u[:, :2] - [GRID.cx, GRID.cy], v[:, :2] - [GRID.cx, GRID.cy]
    radial = a / np.linalg.norm(a, axis=1, keepdims=True) + b / np.linalg.norm(
        b, axis=1, keepdims=True
    )
    direction = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    mid = (u + v) / 2
    mid[:, :2] = [GRID.cx, GRID.cy] + direction * (
        (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) / 2
    )[:, None]
    return mid, np.column_stack((direction, np.zeros(len(u))))


def check(folder, cache, refs, library):
    groups = []
    with np.load(folder / "source.npz") as ids:
        for i, (_, _, p) in enumerate(sheets(folder / "strips.zip", allow_strips=True)):
            if i >= 2:
                break
            owner = ids[str(i)]
            for name, axis, u, v in edges(p, owner):
                groups.append((i, name, axis, len(u), u, v))
    u = np.concatenate([g[4] for g in groups])
    v = np.concatenate([g[5] for g in groups])
    mid, unit = midpoints(u, v)
    print("Testing", len(u), "edges", flush=True)
    mask = probes(mid, unit, cache, blocks(MANIFEST), 1)
    d, k = nearest(np.vstack([u, v, mid]), library, refs)
    du, dv, dm = d.reshape(3, -1)
    ku, kv, _ = k.reshape(3, -1)
    rows = []
    start = 0
    for i, name, axis, n, _, _ in groups:
        s = slice(start, start + n)
        both = (du[s] <= 9) & (dv[s] <= 9)
        delta = np.abs(ku[s] - kv[s])
        rows.append(
            {
                "strip": i,
                "edge": name,
                "axis": axis,
                "total": n,
                **summarize(mask[:, s]),
                "mid3": int((dm[s] <= 9).sum()),
                "both3": int(both.sum()),
                "same3": int((both & (delta == 0)).sum()),
                "skip3": int((both & (delta > 1)).sum()),
            }
        )
        start += n
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "refs", "library", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = check(args.folder, args.cache, args.refs, args.library)
    table(args.output, rows)
    for kind in ("chart", "added", "interior"):
        print(
            kind,
            {
                k: sum(r[k] for r in rows if r["edge"] == kind)
                for k in list(rows[0])[3:]
            },
        )
