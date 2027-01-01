"""Sample the papyrus and the corresponding XY slice at an exported seam."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from join_scan import crop, fetch, keys, sample, url
from passage_edges import unit
from repair import read_mesh


def example(folder, scan):
    """Take the middle of the longest run with ten intact columns on each side."""
    record = json.loads((folder / "layout.json").read_bytes())
    chosen = None
    best = 0
    for item in record["segments"]:
        root = (folder / item["folder"]).resolve()
        if root.parent != folder.resolve():
            raise ValueError("Invalid segment path")
        grid, meta = read_mesh(root, native=False)
        if meta.get(
            "scale_factor"
        ) != 0.25 or f"/{meta.get('volume_uuid')}-" not in url(scan):
            raise ValueError("Wrong CT volume")
        for left, right in zip(item["tiles"], item["tiles"][1:]):
            x = right["column"]
            if min(left["width"], right["width"]) < 10:
                continue
            bank = grid[:, x - 10 : x + 10]
            ok = np.all(bank[:, :, 2] > 0, axis=1)
            edges = np.diff(np.r_[False, ok, False].astype(int))
            for start, stop in zip(
                np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            ):
                if stop - start < 20 or stop - start <= best:
                    continue
                y = (start + stop) // 2
                chosen = (
                    bank[y - 10 : y + 10].copy(),
                    left["map"],
                    right["map"],
                    int(y),
                    x,
                )
                best = stop - start
    if chosen is None:
        raise ValueError("No complete window")
    return chosen


def coordinates(p):
    t = np.linspace(0, 19, 343)
    grid = np.array(np.meshgrid(t, t, indexing="ij"))
    xyz = np.stack(
        [map_coordinates(axis, grid, order=1) for axis in p.transpose(2, 0, 1)], -1
    )
    down, across = np.gradient(xyz, axis=(0, 1))
    normal = unit(np.cross(across, down))
    z = int(np.rint(xyz[171, 171, 2]))
    # Intersect each column with the same native XY plane.
    crossings = []
    for col in range(xyz.shape[1]):
        line = xyz[:, col]
        ids = np.flatnonzero((line[:-1, 2] > z) != (line[1:, 2] > z))
        if len(ids) != 1:
            continue
        a, b = line[ids[0] : ids[0] + 2]
        crossings.append((col, *(a + (b - a) * ((z - a[2]) / (b[2] - a[2])))[:2]))
    xy = xyz[171, 171, :2].round().astype(int)
    y, x = np.mgrid[-171:172, -171:172]
    plane = np.stack([x + xy[0], y + xy[1], np.full_like(x, z)], axis=2)
    return xyz, normal, plane, crossings


def limits(xyz, plane):
    a, b = xyz.reshape(-1, 3), plane.reshape(-1, 3)
    return np.floor(np.minimum(a.min(0) - 7, b.min(0))).astype(int), np.ceil(
        np.maximum(a.max(0) + 7, b.max(0))
    ).astype(int)


def stretch(p):
    a, b = np.percentile(p, [1, 99.8])
    return ((p - a) * (255 / max(1, b - a))).clip(0, 255).astype(np.uint8)


def render(cache, scan, info, out, download):
    p, left, right, y, x = info
    xyz, normal, plane, hits = coordinates(p)
    lo, hi = limits(xyz, plane)
    if download:
        fetch(cache, scan, keys(lo, hi), 3, 0.45)
    if (cache / scan / "origin.txt").read_text().strip() != url(scan):
        raise ValueError("Wrong CT cache")
    block = crop(cache, scan, lo, hi)
    texture = stretch(
        np.maximum.reduce([sample(block, xyz + normal * h, lo) for h in range(-5, 6)])
    )
    raw = stretch(sample(block, plane, lo))
    marked = np.repeat(raw[..., None], 3, axis=2)
    for col, a, b in hits:
        i, j = np.rint([a, b]).astype(int) - plane[0, 0, :2]
        if 0 <= i < 343 and 0 <= j < 343:
            marked[j, i] = [255, 164, 38] if col < 171 else [38, 202, 255]
    # A white gutter separates the input edges at the same cut.
    split = texture.copy()
    split[:, 163:180] = 255
    panels = [np.repeat(im[..., None], 3, axis=2) for im in (split, texture, raw)]
    panels.append(marked)
    result = np.full((343, 4 * 343 + 3 * 10, 3), 255, np.uint8)
    for k, panel in enumerate(panels):
        result[:, 353 * k : 353 * k + 343] = panel
    Image.fromarray(result).save(out)
    print(left, right, y, x, plane[171, 171].tolist(), len(hits))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", choices=["PHerc0332", "PHerc1451"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    render(args.cache, args.scan, example(args.folder, args.scan), args.out, args.fetch)
