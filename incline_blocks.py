"""Trace an M7 block automatically, including a support halo around its edges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from bands import BANDS, manifest
from incline import SIDE, export, grid, inputs, predict
from incline_train import weights
from march_local import March
from radial import decode

# One populated block per held-out band and two blocks on a different scan.
REGIONS = {
    "low": ("PHerc0175A", (6, 9, 7), 0),
    "high": ("PHerc0175A", (5, 5, 12), 2),
    "middle": ("PHerc0175A", (4, 5, 10), 1),
    "east": ("PHerc0800", (8, 6, 8), 2),
    "west": ("PHerc0800", (9, 4, 8), 2),
}


def block(cache, scroll, xyz):
    """One 768-voxel cube with 256 native voxels of neighbourhood."""
    lo = np.asarray(xyz[::-1]) * 192 - 64
    data = np.zeros((320, 320, 320), "u1")
    for band, (name, z0) in BANDS.items():
        if name != scroll:
            continue
        for k, parts in enumerate(manifest(cache, band)):
            for path, y, x in parts:
                start = np.array([z0 + k, y, x]) * 192
                a = np.maximum(start, lo)
                b = np.minimum(start + 192, lo + 320)
                if np.any(b <= a):
                    continue
                dest = tuple(slice(i, j) for i, j in zip(a - lo, b - lo, strict=True))
                source = tuple(
                    slice(i, j) for i, j in zip(a - start, b - start, strict=True)
                )
                data[dest] = decode(path)[source] > 0
    return lo[::-1] * 4, data


def seeds(v, stride=32):
    """Every bounded peak on a fixed square lattice, in both directions."""
    if v.shape != (320, 320, 320) or not 16 <= stride <= 64:
        raise ValueError("Expected a padded block and a stride in [16,64]")
    sites = np.arange(64 + stride // 2, 256, stride)
    z, c = np.meshgrid(sites, sites, indexing="ij")
    for axis in (0, 1):
        rays = (v if axis == 0 else v.swapaxes(1, 2))[z.ravel(), c.ravel()]
        changes = np.diff(np.pad((rays > 0).astype("i1"), ((0, 0), (1, 1))), axis=-1)
        j, start = np.where(changes == 1)
        stop = np.where(changes == -1)[1]
        d = (start + stop - 1) * 2
        good = (stop - start <= 6) & (d >= 256) & (d < 1024)
        for idx, depth in zip(j[good], d[good], strict=True):
            pos = [int(depth), 4 * int(c.ravel()[idx]), 4 * int(z.ravel()[idx])]
            if axis:
                pos[0], pos[1] = pos[1], pos[0]
            yield pos


def automatic(v, origin, net, kernel, stride=32):
    marks = np.unique(list(seeds(v, stride)), axis=0)

    def one(mark):
        lo = np.rint(mark[::-1] / 8).astype(int) * 2 - SIDE // 2
        cut = v[tuple(slice(i, i + SIDE) for i in lo)]
        return inputs(kernel, cut, mark - 4 * lo[::-1])

    with ThreadPoolExecutor(3) as pool:
        for start in range(0, len(marks), 48):
            pts = marks[start : start + 48]
            feats, base, rot = map(np.stack, zip(*pool.map(one, pts), strict=True))
            result = predict(net, feats, base)
            for j, mark in enumerate(pts):
                keep = feats[j, :, :, 25] > 0
                mesh = grid(mark + origin, rot[j], result[j], keep)
                if mesh is not None:
                    yield start + j, mark + origin, mesh


def build(region, cache, models, library, output, stride=32):
    scroll, corner, fold = REGIONS[region]
    if output.exists():
        raise FileExistsError(output)
    origin, v = block(cache, scroll, corner)
    net = weights(models / f"band-{fold}.npz")
    kernel = March(library)
    results = {}
    print(region, "starts", len(np.unique(list(seeds(v, stride)), axis=0)), flush=True)
    for j, _, mesh in automatic(v, origin, net, kernel, stride):
        results[f"piece-{j:05}"] = mesh
    if not results:
        raise ValueError("No sheet found")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **results)
    print(region, "charts", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--region", choices=REGIONS, required=True)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--export", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(2)
    build(a.region, a.cache, a.models, a.library, a.output, a.stride)
    if a.export:
        a.export.mkdir(parents=True, exist_ok=False)
        with np.load(a.output) as data:
            for name in data.files:
                export(a.export / (name + ".tifxyz"), data[name], REGIONS[a.region][0])
