"""Render a TIFXYZ surface into aligned CT layers at level-0 pixel spacing."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import map_coordinates

from repair import read_mesh
from review import contrast


def pixels(grid):
    """Half steps on valid edges and quads only. Never sample through an open mask."""
    h, w = grid.shape[:2]
    xy = np.empty((2 * h - 1, 2 * w - 1, 3), np.float32)
    xy[::2, ::2] = grid
    xy[::2, 1::2] = (grid[:, 1:] + grid[:, :-1]) * 0.5
    xy[1::2] = (xy[::2][1:] + xy[::2][:-1]) * 0.5
    valid = np.empty(xy.shape[:2], bool)
    valid[::2, ::2] = grid[..., 2] > 0
    valid[::2, 1::2] = valid[::2, 2::2] & valid[::2, :-2:2]
    valid[1::2] = valid[2::2] & valid[:-2:2]

    def tangent(axis):
        edge = np.diff(xy, axis=axis)
        near = np.moveaxis(valid, axis, 0)
        np.moveaxis(edge, axis, 0)[~(near[1:] & near[:-1])] = 0
        out = np.zeros_like(xy)
        view = np.moveaxis(out, axis, 0)
        view[1:] += np.moveaxis(edge, axis, 0)
        view[:-1] += np.moveaxis(edge, axis, 0)
        return out

    normals = np.cross(tangent(1), tangent(0))
    norm = np.linalg.norm(normals, axis=-1)
    valid &= norm > 1e-6
    normals /= np.maximum(norm[..., None], 1e-6)
    return xy, normals, valid


def sample_layers(grid, offsets, read, tile=128):
    """Read tightly bounded z,y,x crops. Use one surrounding node for tile tangents."""
    h, w = grid.shape[:2]
    shape = (2 * h - 1, 2 * w - 1)
    out = np.zeros((len(offsets), *shape), np.uint8)
    mask = np.zeros(shape, bool)
    radius = max(map(abs, offsets))
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            top, left = max(y - 1, 0), max(x - 1, 0)
            region = grid[top : y + tile + 1, left : x + tile + 1]
            pts, normals, ok = pixels(region)
            block = np.s_[2 * y : 2 * (y + tile), 2 * x : 2 * (x + tile)]
            a, b = 2 * (y - top), 2 * (x - left)
            ny, nx = mask[block].shape
            inside = np.s_[a : a + ny, b : b + nx]
            good = ok[inside]
            if not good.any():
                continue
            pt, n = pts[inside][good], normals[inside][good]
            extent = radius * np.abs(n)
            lo = np.floor((pt - extent).min(0)).astype(int)
            hi = np.floor((pt + extent).max(0)).astype(int) + 2
            if (lo < 0).any() or np.prod(hi - lo, dtype=float) > 256**3 * 8:
                raise ValueError(
                    "CT bounds exceed the local tile. Check mesh continuity and scale."
                )
            data = read(lo, hi)
            if data is None or tuple(data.shape) != tuple((hi - lo)[::-1]):
                raise ValueError("CT does not cover this region")
            rel = pt - lo.astype(np.float32)
            mask[block] = good
            for layer, offset in zip(out, offsets, strict=True):
                coords = (rel + offset * n)[:, ::-1].T
                layer[block][good] = map_coordinates(
                    data, coords, order=1, mode="nearest"
                )
    return out, mask


def main():
    import zarr

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surface", type=Path)
    p.add_argument("volume", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--radius", type=int, default=16, choices=range(33), metavar="0..32")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    grid, _ = read_mesh(args.surface)
    arr = zarr.open(str(args.volume), mode="r")
    if not hasattr(arr, "shape"):
        arr = arr["0"]
    if len(arr.shape) != 3 or np.dtype(arr.dtype) != np.uint8:
        raise ValueError("Expected a z,y,x uint8 CT volume")

    def crop(lo, hi):
        return arr[tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1], strict=True))]

    offsets = list(range(-args.radius, args.radius + 1))
    layers, mask = sample_layers(grid, offsets, crop)
    if not mask.any():
        raise ValueError("No complete surface neighbourhoods")
    args.out.mkdir(parents=True)
    for i, layer in enumerate(layers):
        tifffile.imwrite(args.out / f"{i:02}.tif", layer, metadata=None)
    Image.fromarray(mask).save(args.out / "mask.png")
    preview = np.zeros_like(layers[0])
    preview[mask] = contrast(layers[args.radius][mask])
    Image.fromarray(preview).save(args.out / "surface.png")
    info = {
        "source": args.surface.name,
        "normal_offsets": offsets,
        "valid_pixels": int(mask.sum()),
    }
    (args.out / "layers.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(layers)} layers, {mask.sum()} valid pixels each")


if __name__ == "__main__":
    main()
