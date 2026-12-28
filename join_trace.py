"""Follow the central row of a Join face for 32 available cells on either side."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from join_ply import chart
from join_scan import crop, fetch, keys, sample
from join_section import portion
from join_sites import centres, spacing
from selvage import unit

SIDE_CELLS = 32
STEPS = 16
HALF_DEPTH = 36


def line(sites, i, root):
    scan = str(sites["scan"])
    r, x, s, y = sites["address"][i]
    left = portion(chart(root, sites["left"][i]), r, x - SIDE_CELLS, 1, SIDE_CELLS)[0]
    right = portion(chart(root, sites["right"][i]), s, y, 1, SIDE_CELLS)[0]
    bridge = sites["xyz"][i, :, 1:3]
    cells = np.concatenate([centres(left, scan), bridge[None], centres(right, scan)])
    # Stop each arm at the first missing cell. Never fill from a different sheet.
    good = np.isfinite(cells).all((1, 2, 3))
    for span in (slice(SIDE_CELLS, None), slice(SIDE_CELLS, None, -1)):
        good[span] = np.logical_and.accumulate(good[span])
    cells[~good] = np.nan
    return cells


def profiles(cells):
    ok = np.isfinite(cells).all((1, 2, 3))
    q = cells[ok]
    start, stop = q.mean(1).transpose(1, 0, 2)
    d = q[:, 1] - q[:, 0]
    t = (np.arange(STEPS) + 0.5) / STEPS
    dy = d[:, 0, None] + (d[:, 1] - d[:, 0])[:, None] * t[:, None]
    norm = np.cross((stop - start)[:, None], dy)
    n = unit(norm.reshape(-1, 3)).reshape(norm.shape)
    mid = start[:, None] + (stop - start)[:, None] * t[:, None]
    pts = (
        mid[:, :, None, :]
        + n[:, :, None, :] * np.arange(-HALF_DEPTH, HALF_DEPTH + 1)[:, None]
    )
    return ok, pts


def extents(pts):
    lo = np.floor(pts.min((1, 2))).astype(int)
    hi = np.ceil(pts.max((1, 2))).astype(int)
    if (hi - lo > 180).any():
        raise ValueError("Unexpected CT span")
    return lo, hi


def needed(cells):
    return keys(*extents(profiles(cells)[1]))


def longitudinal(cache, scan, cells):
    ok, pts = profiles(cells)
    lo, hi = extents(pts)
    out = np.zeros((len(cells), STEPS, HALF_DEPTH * 2 + 1), np.float32)
    for i, a, b, p in zip(np.flatnonzero(ok), lo, hi, pts, strict=True):
        out[i] = sample(crop(cache, scan, a, b), p, a)
    image = out.reshape(-1, out.shape[-1]).T
    good = image[image > 0]
    low, high = np.percentile(good, [1, 99]) if good.size else (0, 255)
    scaled = np.clip(12 + 230 * (image - low) / max(1, high - low), 12, 242)
    return np.where(image, scaled, 0).astype(np.uint8)


def extent(scan, cells):
    q = cells.mean(1)
    ds = np.linalg.norm(q[:, 0] - q[:, 1], axis=-1)
    return float(np.nansum(ds)) * spacing(scan) / 1000


def coverage(scan, cells, pic):
    """Integrate only the sampled steps with nonzero CT at the surface."""
    q = cells.mean(1)
    ds = np.linalg.norm(q[:, 0] - q[:, 1], axis=-1)
    weights = np.repeat(np.nan_to_num(ds), STEPS) * spacing(scan) / 1000 / STEPS
    live = pic[HALF_DEPTH] > 0
    mid = len(live) // 2
    retained = live.copy()
    for side in (slice(mid, None), slice(mid, None, -1)):
        retained[side] = np.logical_and.accumulate(retained[side])
    return [
        round(extent(scan, cells), 6),
        round(weights[live].sum(), 6),
        round(weights[retained].sum(), 6),
    ]


def write_rows(scan, lines, directory):
    with (directory / f"{scan}-rows.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["index", "nominal_mm", "observed_mm", "contiguous_mm"])
        for i, cells in lines.items():
            with Image.open(directory / f"{scan}-{i}-row.png") as im:
                writer.writerow([i, *coverage(scan, cells, np.array(im))])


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
    lines = {i: line(sites, i, a.maps) for i in np.flatnonzero(sites["view"])}
    blocks = set().union(*(needed(cells) for cells in lines.values()))
    print(scan, len(blocks), "blocks")
    if a.download:
        fetch(a.cache, scan, blocks, a.workers, a.max_gib)
    a.out.mkdir(exist_ok=True, parents=True)
    for i, cells in lines.items():
        pic = longitudinal(a.cache, scan, cells)
        Image.fromarray(pic).save(a.out / f"{scan}-{i}-row.png")
        print(i, round(extent(scan, cells), 4), "mm")
    write_rows(scan, lines, a.out)


if __name__ == "__main__":
    main()
