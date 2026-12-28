"""Matched views on 33-by-33-cell charts, reading only intersected blocks."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from join_scan import crop, fetch, keys, sample
from join_section import DEPTHS, planes, surface, wide_selection, window


def boxes(grid):
    valid = np.isfinite(grid).all((2, 3, 4))
    cells = grid[valid].reshape(-1, 4, 3)
    low = np.floor(cells.min(1) - 12).astype(int)
    high = np.ceil(cells.max(1) + 12).astype(int)
    if (high - low > 128).any():
        raise ValueError("Check surface coordinates")
    return low, high


def needed(grid):
    cuts = np.concatenate(planes(grid)).reshape(-1, 3)
    return keys(*boxes(grid)) | keys(np.floor(cuts.min(0)), np.ceil(cuts.max(0)))


def pairs(sites, root):
    for i in wide_selection(sites):
        yield (
            i,
            window(sites, i, root, wide=True),
            window(sites, i, root, wide=True, alternative=True),
        )


def stack(cache, scan, grid):
    """Sample small tiles of the field, without loading its 3D bounding box."""
    from join_section import PIXELS

    h, w = grid.shape[:2]
    image = np.zeros((len(DEPTHS), h * PIXELS, w * PIXELS), np.uint8)
    for j in range(0, h, 4):
        for i in range(0, w, 4):
            section = grid[j : j + 4, i : i + 4]
            low, high = boxes(section)
            if not len(low):
                continue
            a = low.min(0)
            b = high.max(0)
            # Some tiles meet only a corner of the bounding box.
            data = np.zeros(tuple((b - a + 1)[::-1]), np.uint8)
            for key in keys(low, high):
                start = np.array(key[::-1]) * 128
                first = np.maximum(start, a)
                last = np.minimum(start + 127, b)
                target = tuple(map(slice, (first - a)[::-1], (last - a + 1)[::-1]))
                data[target] = crop(cache, scan, first, last)
            points, n = surface(section)
            valid = np.isfinite(points).all(-1)
            target = image[
                :, j * PIXELS : (j + 4) * PIXELS, i * PIXELS : (i + 4) * PIXELS
            ]
            for z, d in enumerate(DEPTHS):
                target[z, valid] = np.rint(
                    sample(data, points[valid] + d * n[valid], a)
                )
    return image


def comparison(cache, scan, index, left, right, out):
    # Identical contrast mapping over both depth stacks and the common XY plane.
    images = [stack(cache, scan, g) for g in (left, right)]
    xy, oblique = planes(left)
    cuts = np.stack([xy, oblique])
    lo = np.floor(cuts.min((0, 1, 2))).astype(int)
    hi = np.ceil(cuts.max((0, 1, 2))).astype(int)
    data = crop(cache, scan, lo, hi)
    images.append(np.rint(sample(data, cuts, lo)).astype(np.uint8))
    values = np.concatenate([im[im > 0] for im in images])
    a, b = np.percentile(values, [1, 99]) if values.size else (0, 255)
    table = np.clip(12 + 230 * (np.arange(256) - a) / max(1, b - a), 12, 242).astype(
        np.uint8
    )
    table[0] = 0
    for kind, array in zip(("join", "near", "cuts"), images, strict=True):
        Image.fromarray(table[np.vstack(array)]).save(
            out / f"{scan}-{index}-{kind}.png"
        )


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
    cases = list(pairs(sites, a.maps))
    blocks = set()
    for _, x, y in cases:
        blocks |= needed(x) | needed(y)
    if a.download:
        fetch(a.cache, scan, blocks, a.workers, a.max_gib)
    a.out.mkdir(exist_ok=True, parents=True)
    for i, x, y in cases:
        comparison(a.cache, scan, i, x, y, a.out)


if __name__ == "__main__":
    main()
