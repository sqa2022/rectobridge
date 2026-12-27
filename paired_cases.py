"""Generate independent PHerc0139 tracing requests from eight registered windings."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from front import angles
from head_to_head import write_table
from layers import download
from train_recenter import problem
from turn_test import reference

TURNS = tuple(range(24, 39, 2))
TASKS = ("extend", "between", "fill")
PITCH = 20.5 / 4
SITES = 6


def centers(grid, turn):
    """Select disjoint 47 by 47 source crops. Avoid the earlier three test crops."""
    full = uniform_filter((grid[..., 2] > 0).astype("f8"), 47, mode="constant")
    choices = np.argwhere(full > 1 - 1e-8)
    earlier = np.random.default_rng(9100 + turn).choice(len(choices), 3, replace=False)
    blocked = np.zeros(full.shape, bool)

    def exclude(y, x):
        blocked[max(0, y - 46) : y + 47, max(0, x - 46) : x + 47] = True

    for pos in choices[earlier]:
        exclude(*pos)
    order = np.random.default_rng(281701 + turn).permutation(len(choices))
    selected = []
    for y, x in choices[order]:
        if blocked[y, x]:
            continue
        selected.append((int(y), int(x)))
        exclude(y, x)
        if len(selected) == SITES:
            return selected
    raise ValueError(f"Only {len(selected)} disjoint sites on W{turn:03d}")


def layouts(turn, site):
    rotation = (turn // 2 + site) % 4
    for j, name in enumerate(TASKS):
        k, s = problem(j + 2)
        yield name, np.rot90(k, rotation).copy(), np.rot90(s, rotation).copy()


def manifest(refs):
    for turn in TURNS:
        grid = reference(refs, download(refs, turn).name)
        for i, (y, x) in enumerate(centers(grid, turn)):
            yield {
                "turn": turn,
                "site": i,
                "row": y,
                "col": x,
                "rotation": (turn // 2 + i) % 4,
            }


def cases(refs, turn):
    grid = reference(refs, download(refs, turn).name)
    coords = np.indices((160, 160), dtype="f4") / 4 + 3
    for i, (y, x) in enumerate(centers(grid, turn)):
        crop = grid[y - 23 : y + 24, x - 23 : x + 24]
        if (crop[..., 2] <= 0).any():
            raise ValueError("Incomplete source crop")
        p = np.stack(
            [map_coordinates(v, coords, order=3) for v in crop.transpose(2, 0, 1)], -1
        )
        n = angles(p, np.ones(p.shape[:2], bool)).reshape(p.shape)
        for name, k, s in layouts(turn, i):
            seed = np.where(k[..., None], p, -1)
            key = f"w{turn:03d}-{i}-{name}"
            yield key, seed, k, s, p, n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("table", type=Path)
    options = parser.parse_args()
    write_table(options.table, list(manifest(options.refs)))
