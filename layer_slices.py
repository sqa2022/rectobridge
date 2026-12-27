"""Resample registered CT strips along the source normals of two test pairs."""

import argparse
from pathlib import Path

import numpy as np

from adjacent import probes
from head_to_head import source
from march import unit
from review import contrast
from trace_plates import read_ct
from turn_render import CENTRES
from turn_test import reference

CASES = (57, 58)
OFFSETS = np.arange(-15, 54, dtype="f4")


def region(i):
    y, x = CENTRES[i - 56]
    return np.s_[y - 24 : y + 25, x - 24 : x + 25]


def sample(volume, g, i):
    mask, _, n = probes(g)
    normal = np.zeros_like(g)
    normal[mask] = n
    box = region(i)
    if not mask[box].all():
        raise ValueError("Incomplete source crop")
    return strips(volume, g[box], normal[box])


def strips(volume, points, normals):
    """One native CT section per grid row, resampled every 1/20 interval."""
    if points.shape != (49, 49, 3) or normals.shape != points.shape:
        raise ValueError("Expected a 49 by 49 patch with normals")
    t = np.arange(961, dtype="f4") / 20
    a = np.minimum(t.astype(int), 47)
    w = (t - a).astype("f4")[:, None]

    def dense(x):
        return x[:, a] * (1 - w) + x[:, a + 1] * w

    centre = dense(points)
    normal = unit(dense(normals))
    rows = []
    for j in range(0, len(centre), 4):
        q = centre[j : j + 4, None] + OFFSETS[:, None, None] * normal[j : j + 4, None]
        rows.append(read_ct(volume, q.reshape(-1, 3)).reshape(q.shape[:-1]))
    return contrast(np.concatenate(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    v = source("PHerc0139", args.cache)
    for i in CASES:
        g = reference(args.refs, f"0139_w{i:03}")
        img = sample(v, g, i)
        np.save(args.out / f"w{i:03}.npy", img)
        print(i, img.shape, flush=True)


if __name__ == "__main__":
    main()
