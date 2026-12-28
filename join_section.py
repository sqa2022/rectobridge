"""Local CT fields with explicit gaps between unconnected source cells."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from join_ply import chart
from join_scan import crop, fetch, keys, sample
from join_sites import centres, lot

DEPTHS = np.arange(-12, 13)
PIXELS = 16
CUT = 48


def portion(atlas, row, col, height, width):
    """Read four corners per face. Negative indices must not wrap to the other side."""
    xyz, _, faces = atlas
    rows = row + np.arange(height)[:, None]
    cols = col + np.arange(width)[None, :]
    ok = (rows >= 0) & (rows < faces.shape[0]) & (cols >= 0) & (cols < faces.shape[1])
    i, j = np.where(ok)
    i, j = i[faces[row + i, col + j]], j[faces[row + i, col + j]]
    cells = np.full((height, width, 2, 2, 3), np.nan)
    for y, x in np.ndindex(2, 2):
        cells[i, j, y, x] = xyz[row + i + y, col + j + x]
    return cells


def wide_selection(sites, count=8):
    different = (sites["address"][:, 2:] != sites["closest"]).any(1)
    ids = np.flatnonzero((sites["kind"] == "join") & different)
    choices = {}
    for i in ids:
        key = (sites["left"][i], sites["right"][i])
        choices.setdefault(key, []).append(int(i))
    pairs = sorted(choices, key=lambda k: lot(*k))[:count]
    return [choices[k][len(choices[k]) // 2] for k in pairs]


def window(sites, idx, root, *, wide=False, alternative=False):
    scan = str(sites["scan"])
    left, right = sites["left"][idx], sites["right"][idx]
    r, x, s, y = sites["address"][idx]
    h, w = (5, 6) if sites["view"][idx] == 2 else (2, 2)
    if wide:
        h = w = 16
    if alternative:
        s, y = sites["closest"][idx]
    shape = (2 * h + 1, 2 * w + 1)
    grid = np.full((*shape, 2, 2, 3), np.nan)
    grid[:, :w] = centres(portion(chart(root, left), r - h, x - w, 2 * h + 1, w), scan)
    grid[:, w + 1 :] = centres(
        portion(chart(root, right), s - h, y, 2 * h + 1, w), scan
    )
    gap = sites["address"] - [r, x, s, y]
    inset = (
        (sites["left"] == left) & (sites["right"] == right) & (sites["kind"] == "join")
    )
    inset &= (
        (gap[:, 0] == gap[:, 2])
        & (gap[:, 1] == 0)
        & (gap[:, 3] == 0)
        & (abs(gap[:, 0]) <= h)
    )
    if alternative:
        grid[h, w, :, 0] = grid[h, w - 1, :, 1]
        grid[h, w, :, 1] = grid[h, w + 1, :, 0]
    else:
        grid[gap[inset, 0] + h, w] = sites["xyz"][inset, :, 1:3]
    if not np.isfinite(grid[h, w - 1 : w + 2]).all():
        raise ValueError("Missing central source or bridge")
    return grid


def fields(sites, root):
    return {int(i): window(sites, i, root) for i in np.flatnonzero(sites["view"])}


def surface(grid):
    """Bilinear face positions and geometric normals at the pixel centres."""
    t = (np.arange(PIXELS) + 0.5) / PIXELS
    u, v = t[:, None], t[:, None, None]
    base = grid[:, :, 0, 0, None, None]
    x = grid[:, :, 0, 1, None, None] - base
    y = grid[:, :, 1, 0, None, None] - base
    bend = grid[:, :, 1, 1, None, None] - base - x - y
    pts = base + u * x + v * y + u * v * bend
    normal = np.cross(x + v * bend, y + u * bend)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)

    def image(a):
        return a.transpose(0, 2, 1, 3, 4).reshape(
            grid.shape[0] * PIXELS, grid.shape[1] * PIXELS, 3
        )

    return image(pts), image(normal)


def planes(grid):
    p = grid[grid.shape[0] // 2, grid.shape[1] // 2]
    a, b = p.mean(0)
    mid = (a + b) / 2
    direction = b - a
    nx = np.linalg.norm(direction)
    u = direction / nx
    n = np.cross(u, (p[1] - p[0]).mean(0))
    n /= np.linalg.norm(n)
    r = np.arange(-CUT, CUT + 1)
    xy = mid + r[:, None] * np.array([1, 0, 0]) + r[:, None, None] * np.array([0, 1, 0])
    oblique = mid + r[:, None] * u + r[:, None, None] * n
    return xy, oblique


def bounds(grid):
    corners = grid.reshape(-1, 3)
    cuts = np.concatenate(planes(grid)).reshape(-1, 3)
    low = np.minimum(np.nanmin(corners, axis=0) - 12, cuts.min(0))
    high = np.maximum(np.nanmax(corners, axis=0) + 12, cuts.max(0))
    if not np.isfinite([low, high]).all() or max(high - low) > 1024:
        raise ValueError("Invalid field extent")
    return np.floor(low).astype(int), np.ceil(high).astype(int)


def render(cache, scan, grid):
    lo, hi = bounds(grid)
    vol = crop(cache, scan, lo, hi)
    centre, n = surface(grid)
    ok = np.isfinite(centre).all(-1)
    depth = np.zeros((len(DEPTHS), *ok.shape), np.float32)
    for i, d in enumerate(DEPTHS):
        depth[i, ok] = sample(vol, centre[ok] + d * n[ok], lo)
    cuts = np.array([sample(vol, p, lo) for p in planes(grid)])
    data = np.concatenate([depth.ravel(), cuts.ravel()])
    present = data[data > 0]
    if not len(present):
        low, high = 0, 255
    else:
        low, high = np.percentile(present, [1, 99])

    def scale(a):
        return np.where(
            a > 0, np.clip(12 + 230 * (a - low) / max(high - low, 1), 12, 242), 0
        ).astype(np.uint8)

    return scale(depth), scale(cuts), [round(low, 2), round(high, 2)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sites", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-gib", type=float, default=5)
    a = p.parse_args()
    with np.load(a.sites) as src:
        sites = dict(src)
    scan = str(sites["scan"])
    grids = fields(sites, a.maps)
    blocks = keys(*zip(*(bounds(g) for g in grids.values()), strict=True))
    print(scan, len(blocks), "blocks")
    if a.download:
        fetch(a.cache, scan, blocks, a.workers, a.max_gib)
    a.out.mkdir(exist_ok=True, parents=True)
    for i, g in grids.items():
        depth, cuts, _contrast = render(a.cache, scan, g)
        for name, stack in (("depth", depth), ("cuts", cuts)):
            Image.fromarray(np.vstack(stack)).save(a.out / f"{scan}-{i}-{name}.png")


if __name__ == "__main__":
    main()
