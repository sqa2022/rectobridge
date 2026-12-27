"""Render intervening sheets and registered axial cuts on PHerc0139."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from brackets import coordinates
from head_to_head import source
from infill import WEIGHTS, inputs, load, predict
from infill_study import OPEN, file, fold
from review import contrast
from turn_render import section, texture

# Centres chosen by available scan coverage and common reference support.
CENTERS = {
    (46, 47): (243, 155, 18),
    (43, 45): (243, 150, 14),
    (47, 49): (250, 160, 18),
    (36, 39): (254, 125, 10),
    (38, 41): (239, 138, 12),
    (52, 55): (321, 363, 14),
    (47, 51): (117, 347, 5),
    (57, 59): (273, 364, 18),
    (25, 29): (283, 174, 5),
}
ROOT = Path(__file__).resolve().parent


def fields(rays, depths, box):
    return [rays.surface(d)[box].astype("f4") for d in depths]


def inspect(ct, rays, depths, center, out):
    row, col, radius = center
    box = np.s_[row - radius : row + radius + 1, col - radius : col + radius + 1]
    patches = fields(rays, depths, box)
    if not np.isfinite(patches).all():
        raise ValueError("No common reference in this window")
    mask = np.ones(patches[0].shape[:2], bool)
    textures = np.stack([texture(ct, q, mask, 14)[0] for q in patches])
    pos = np.rint(patches[0][radius, radius]).astype(int)
    half = np.array([88, 60, 12])
    lo = pos - half
    with ThreadPoolExecutor(4) as pool:
        slab = ct.crop(lo, pos + half + 1, pool)
    cuts = contrast(slab[::2])
    lines = {}
    for j, mesh in enumerate(patches):
        for s in range(len(cuts)):
            lines[f"m{j}z{s}"] = section(mesh, int(lo[2] + 2 * s), lo[:2])
    np.savez_compressed(out, textures=contrast(textures), cuts=cuts, lo=lo, **lines)


def render(ct, work, refs, scratch, nets, pair):
    import between

    a, b = pair
    lower, upper = [coordinates(refs / f"0139_w{i:03}") for i in pair]
    rays = between.bracket(lower, upper)
    with np.load(file(work, a, b)) as data:
        np.testing.assert_array_equal(rays.mask, data["mask"])
        np.testing.assert_allclose(rays.width, data["width"], atol=1e-6)
        signal = np.unpackbits(data["data"], axis=1)
        x = inputs(rays.mask, rays.width, signal)
        k = None if pair == OPEN else b - a - 1
        _, z, _ = predict(nets[fold(a, b)], x, rays.width, k)
        other = between.solve(rays, signal, z.shape[1])
        for j in range(z.shape[1]):
            depths = [other.even[:, j], other.estimate[:, j], z[:, j]]
            if pair != OPEN:
                depths.append(data["truth"][:, j])
            path = scratch / f"{a}-{b}-{j + 1}.npz"
            inspect(ct, rays, depths, CENTERS[pair], path)
            print(path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    args = p.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    nets = {key: load(value) for key, value in WEIGHTS.items()}
    ct = source("PHerc0139", args.cache)
    for pair in CENTERS:
        render(ct, args.work, args.refs, args.scratch, nets, pair)


if __name__ == "__main__":
    main()
