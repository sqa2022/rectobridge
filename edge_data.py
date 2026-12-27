"""Build the scroll-disjoint training samples for the one-sided growth model."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from march import STEP, profiles, unit
from prepare import Volume, index


def examples(strips):
    counts = defaultdict(int)
    for r in index(strips):
        name = r["scroll"]
        counts[name] += 1
        # Reserve both scrolls from the public RectoLocalScrollSolvers cases.
        if name in {"PHerc0211", "PHerc0139"}:
            continue
        if counts[name] <= {"train": 2, "val": 4, "test": 10}[r["split"]]:
            yield r


def box(xyz):
    lo = np.floor(xyz.min((0, 1)) - 20).astype(int)
    hi = np.ceil(xyz.max((0, 1)) + 21).astype(int)
    return lo, hi


def data(row, strips, cache, workers):
    xyz = np.load(strips / (row["id"] + ".npy"))
    vol = Volume(row["scan"], row["scroll"], cache)
    lo, hi = box(xyz)
    scan = vol.crop(lo, hi, workers)
    if scan is None:
        raise ValueError(f"{row['id']} outside allowed CT region")
    return xyz - lo.astype(np.float32), scan, lo


def sample(grid, scan, count, rng):
    smooth = gaussian_filter(grid, (1.8, 1.8, 0))
    dy, dx = np.gradient(smooth, axis=(0, 1))
    y = rng.integers(STEP, len(grid) - STEP, count)
    x = rng.integers(STEP, grid.shape[1] - STEP, count)
    side = rng.integers(0, 4, count)
    sy, sx = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])[side].T
    f = unit(dy[y, x] * sy[:, None] + dx[y, x] * sx[:, None])
    normal = unit(np.cross(dx[y, x], dy[y, x]))
    normal *= rng.choice([-1, 1], (count, 1))
    v = np.cross(normal, f)
    noise = rng.standard_normal((3, count, 1), dtype=np.float32)
    p = grid[y, x] + normal * np.clip(noise[0] * 1.35, -3.5, 3.5)
    u = unit(f + noise[1] * 0.2 * normal)
    v = unit(v + noise[2] * 0.075 * np.cross(u, v))
    depths = []
    for t in (0, STEP // 2, STEP):
        delta = grid[y + sy * t, x + sx * t] - p
        depths.append(np.sum(delta * np.cross(u, v), axis=1))
    return profiles(scan, p, u, v), np.column_stack(depths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strips", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(6) as workers:
        for r in examples(args.strips):
            if r["split"] == "test":
                continue
            path = args.out / (r["id"] + ".npz")
            grid, scan, _ = data(r, args.strips, args.cache, workers)
            rng = np.random.default_rng(int(r["rank"][:16], 16))
            count = 16384 if r["split"] == "train" else 4096
            a, b = sample(grid, scan, count, rng)
            np.savez(path, image=a.astype(np.float16), y=b)
            print(r["split"], r["id"], len(b), flush=True)


if __name__ == "__main__":
    main()
