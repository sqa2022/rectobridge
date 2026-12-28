"""Extend native multi-turn strips with local contacts from a second sweep."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt

from height import GRID
from mates import table
from radial import Grid, Patch, area_cm2, connected, credit, sheets
from repair import write_mesh
from roll import merge
from slab import Sheet
from stagger import patch

ROOT = Path(__file__).parent / "results"
TARGET = Grid(0, 12, 768)
W = TARGET.angles


def strips(native, routes):
    items = list(sheets(native))
    if items[0][0] != Grid(1344, 12, W):
        raise ValueError("Need the original PHerc0139 sweep")
    with routes.open() as f:
        for row in csv.DictReader(f):
            ids = [int(k) for k in row["charts"].split()]
            candidates = [
                p
                for p, _ in merge(items, ids)
                if p.row == int(row["row"])
                and p.column == int(row["column"])
                and p.radius.shape == (int(row["height"]), int(row["width"]))
            ]
            if len(candidates) != 1:
                raise ValueError("Strip no longer reproduces")
            p = candidates[0]
            yield Patch(p.row + 112, p.column, p.radius)


def register(anchors, archive):
    """On every common Z plane vote for one strip and angular turn per donor."""
    lo = 1344 // 24
    n = (8640 - 1344) // 24
    slots = np.zeros((n, W, 641), "u2")
    ids = [None]
    for i, anchor in enumerate(anchors):
        y, x = np.nonzero(anchor.radius)
        g = y + anchor.row
        mask = (g % 2 == 0) & (g // 2 >= lo) & (g // 2 < lo + n)
        turn, col = divmod((x + anchor.column)[mask], W)
        dep = (anchor.radius[y[mask], x[mask]].astype(int) + 16) // 32
        start = len(ids)
        if not len(turn):
            continue
        ids.extend((i, k) for k in range(int(turn.max()) + 1))
        if len(ids) > 65536:
            raise ValueError("Too many turns")
        slots[g[mask] // 2 - lo, col, dep] = start + turn
    for j, (grid, _, p) in enumerate(sheets(archive)):
        if grid != GRID:
            raise ValueError("Expected the full-height PHerc0139 grid")
        y, x = np.nonzero(p.radius)
        g = y + p.row
        mask = (g % 3 == 0) & (g // 3 >= lo) & (g // 3 < lo + n)
        dep = (p.radius[y[mask], x[mask]].astype(int) + 16) // 32
        valid = dep < slots.shape[2]
        a = slots[g[mask][valid] // 3 - lo, (x[mask] + p.column)[valid], dep[valid]]
        counts = np.bincount(a, minlength=len(ids))
        counts[0] = 0
        best = counts.argmax()
        votes = int(counts[best])
        counts[best] = 0
        if votes >= 64 and votes >= 2 * counts.max():
            i, k = ids[best]
            yield i, k, j, votes


def project(p, k):
    """Interpolate between adjacent donor rows only when both are present."""
    start = (p.row * 2 + 2) // 3
    stop = (p.row + len(p.radius) - 1) * 2 // 3
    row = np.arange(start, stop + 1) * 3
    a = p.radius[row // 2 - p.row].astype(int)
    b = p.radius[(row + 1) // 2 - p.row].astype(int)
    d = np.where(
        (a > 0) & (b > 0) & (abs(a - b) <= 18 * 8), np.rint((a + b) * 0.5) / 8, 0
    )
    return Sheet(0, start, p.column + W * k, d.astype("f"), 0.0)


def check(base, other):
    """Inspect the intermediate Z rows excluded from voting."""
    y = max(base.row, other.row)
    x = max(base.column, other.column)
    h = min(base.row + len(base.radius), other.row + len(other.depth)) - y
    w = min(base.column + base.radius.shape[1], other.column + other.depth.shape[1]) - x
    if w <= 0 or h <= 0:
        return 0, 0, 0
    y0 = y + int(y % 2 == 0)
    a = base.radius[
        y0 - base.row : y - base.row + h : 2, x - base.column : x - base.column + w
    ]
    b = other.depth[
        y0 - other.row : y - other.row + h : 2, x - other.column : x - other.column + w
    ]
    ok = (a > 0) & (b > 0)
    delta = abs(a[ok] / 8 - b[ok])
    return len(delta), int((delta <= 3).sum()), int((delta > 8).sum())


def local_contact(base, other, limit=80):
    """Keep the part nearer to agreement than to a conflicting surface."""
    ref = np.zeros_like(other.depth)
    y, x = base.row - other.row, base.column - other.column
    a, b = max(0, y), max(0, x)
    i, j = (
        min(len(ref), y + len(base.radius)),
        min(ref.shape[1], x + base.radius.shape[1]),
    )
    if i <= a or j <= b:
        return None
    ref[a:i, b:j] = base.radius[a - y : i - y, b - x : j - x] / 8
    shared = (ref > 0) & (other.depth > 0)
    agree = shared & (abs(ref - other.depth) <= 3)
    if not agree.any():
        return None
    bad = shared & ~agree
    near = distance_transform_cdt(~agree)
    keep = near <= limit
    if bad.any():
        far = distance_transform_cdt(~bad)
        keep &= (far >= 3) & (near < far)
    return Sheet(0, other.row, other.column, np.where(keep, other.depth, 0), 0.0)


def trim_bends(grid, old):
    """Reject a continuation if either one-step tangent misses by over four voxels."""
    remove = np.zeros_like(old)
    for axis in (0, 1):
        r = grid.swapaxes(0, axis)
        native = old.swapaxes(0, axis)
        cut = remove.swapaxes(0, axis)
        for sign in (1, -1):
            a = r[::sign]
            b = native[::sign]
            i, j = np.nonzero(b[:-1] & ~b[1:] & (a[1:] > 0))
            left, right = a[i, j], a[i + 1, j]
            prev = a[(i - 1).clip(0), j]
            nxt = a[(i + 2).clip(max=len(a) - 1), j]
            step = right - left
            fail = (abs(step) > 12) | (
                (i > 0) & (prev > 0) & (abs(step - left + prev) > 4)
            )
            fail |= (i + 2 < len(a)) & (nxt > 0) & (abs(step - nxt + right) > 4)
            cut[::sign][i[fail] + 1, j[fail]] = True
    grid[remove] = 0


def extend(base, donors, smooth=True):
    """Preserve native radii and admit connected extensions around measured contacts."""
    if not donors:
        return base
    row = min(base.row, min(s.row for s in donors))
    col = min(base.column, min(s.column for s in donors))
    h, w = base.radius.shape
    end = max(base.row + h, max(s.row + len(s.depth) for s in donors))
    stop = max(base.column + w, max(s.column + s.depth.shape[1] for s in donors))
    if (end - row) * (stop - col) > 16000000:
        raise ValueError("Split the strip")
    grid = np.zeros((end - row, stop - col), "f")
    y, x = base.row - row, base.column - col
    grid[y : y + h, x : x + w] = base.radius / 8
    for s in donors:
        patch(grid, row, col, s)
    if smooth:
        original = np.zeros_like(grid, bool)
        original[y : y + h, x : x + w] = base.radius > 0
        trim_bends(grid, original)
    for i, j, d in connected(np.where(grid > 0, grid, np.nan)):
        if i > y or j > x or i + len(d) < y + h or j + d.shape[1] < x + w:
            continue
        a = d[y - i : y - i + h, x - j : x - j + w]
        valid = base.radius > 0
        if np.array_equal(a[valid] * 8, base.radius[valid]):
            return Patch(row + i, col + j, np.rint(d * 8).astype("u2"))
    raise RuntimeError("Original component did not survive")


def plan(anchors, archive, strict=False):
    votes = {v: (i, k, n) for i, k, v, n in register(anchors, archive)}
    donors = defaultdict(list)
    rows = []
    for j, (_, _, p) in enumerate(sheets(archive)):
        if j not in votes:
            continue
        i, k, n = votes[j]
        s = project(p, k)
        total, agree, far = check(anchors[i], s)
        if strict:
            ok = total >= 32 and agree >= 0.94 * total and far == 0
        else:
            ok = False
            if total >= 32 and agree >= 0.8 * total:
                s = local_contact(anchors[i], s)
                if s is not None:
                    remaining, good, _ = check(anchors[i], s)
                    ok = remaining >= 32 and remaining == good
        rows.append(
            {
                "strip": i,
                "turn": k,
                "donor": j,
                "votes": n,
                "tested": total,
                "within3": agree,
                "over8": far,
                "accepted": int(ok),
            }
        )
        if ok:
            donors[i].append((n, j, s))
    return donors, rows


def run(archive, out, count, mode):
    anchors = list(strips(ROOT / "radial-scan.zip", ROOT / "roll-strips.csv"))
    donors, rows = plan(anchors, archive, mode == "strict")
    out.mkdir(parents=True, exist_ok=False)
    table(out / "links.csv", rows)
    summary = []
    for i, p in enumerate(anchors):
        available = [t for _, _, t in sorted(donors[i], reverse=True)]
        extended = extend(p, available, mode == "smooth")
        before = area_cm2(p.xyz(TARGET))
        xyz = extended.xyz(TARGET)
        after = area_cm2(xyz)
        info = {
            "strip": i,
            "donors": len(available),
            "before": before,
            "after": after,
            "original": int(np.count_nonzero(p.radius)),
            "vertices": int(np.count_nonzero(extended.radius)),
            "turns": extended.radius.shape[1] / W,
        }
        summary.append(info)
        if i < count:
            folder = out / f"strip-{i:03d}.tifxyz"
            write_mesh(folder, xyz, scale=1 / TARGET.dz)
            provenance = credit()
            provenance.update(
                mode=mode,
                strip=info,
                changes="Two radial sampling grids with contact-guided extension of the native strip.",
            )
            (folder / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
            print(info, flush=True)
    table(out / "extended.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--export", type=int, default=1)
    cli.add_argument("--mode", choices=("smooth", "local", "strict"), default="smooth")
    args = cli.parse_args()
    run(args.archive, args.out, args.export, args.mode)
