"""Build independent offline CT and editable surface views for the PHerc0800 proposals."""

import argparse
import base64
import gzip
import io
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from prepare import HOST, SIDE, Volume
from review import contrast
from unroll import pixels
from workbench import datasets

SCAN = HOST + "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0"
HALF = 48
OFFSETS = (-4, 0, 4)
HERE = Path(__file__).resolve().parent


def centres(points):
    """One actual edit per component, nearest its centroid in grid coordinates."""
    out = []
    for group in np.unique(points[:, 2]):
        chosen = points[points[:, 2] == group, :2]
        dist = np.sum((chosen - chosen.mean(0)) ** 2, axis=1)
        x, y = chosen[dist.argmin()]
        out.append((int(group), int(x), int(y), len(chosen)))
    return sorted(out, key=lambda a: (-a[3], a[0]))


def bricks(lo, hi):
    """Chunk addresses for small inclusive xyz boxes, including trilinear support."""
    a, b = lo // SIDE, hi // SIDE
    if np.any(b - a > 1):
        raise ValueError("Sample stencil exceeds chunk width")

    shape = tuple(b.max(axis=0) + 1)

    def codes(c):
        return set(np.unique(np.ravel_multi_index(c.T, shape)).tolist())

    names = codes(a)
    edges = (a != b).any(1)
    a, b = a[edges], b[edges]
    for pick in itertools.product([0, 1], repeat=3):
        names.update(codes(np.where(pick, b, a)))
    return {tuple(np.unravel_index(i, shape)) for i in names}


def sample_scan(mesh, groups, volume, workers):
    """Gather the two flanking layers, centre layer and one native XY cut per gap."""
    pos, normal, valid = pixels(mesh)
    p, n = pos[valid], normal[valid]
    extent = max(map(abs, OFFSETS)) * np.abs(n)
    low = np.floor(p - extent).astype(int)
    high = np.floor(p + extent).astype(int) + 1
    origins = np.rint([mesh[y, x] for _, x, y, _ in groups]).astype(int)
    left = origins - [HALF, HALF, 0]
    right = origins + [HALF - 1, HALF - 1, 0]
    lo = np.minimum(low.min(0), left.min(0))
    hi = np.maximum(high.max(0), right.max(0)) + 1
    if (
        np.any(lo < 0)
        or np.any(hi > volume.end)
        or np.prod(hi - lo, dtype=float) > 512**3 * 3
    ):
        raise ValueError("Surface exceeds the eligible scan crop")
    addresses = sorted(bricks(low, high) | bricks(left, right))
    crop = np.zeros(tuple((hi - lo)[::-1]), np.uint8)
    for xyz, block in zip(addresses, workers.map(volume.read, addresses), strict=True):
        zero = np.array(xyz) * SIDE
        a, b = np.maximum(lo, zero), np.minimum(hi, zero + SIDE)
        src = tuple(map(slice, (a - zero)[::-1], (b - zero)[::-1]))
        dst = tuple(map(slice, (a - lo)[::-1], (b - lo)[::-1]))
        crop[dst] = block[src]

    layers = np.zeros((len(OFFSETS), *valid.shape), np.uint8)
    for layer, d in zip(layers, OFFSETS, strict=True):
        coords = (p + d * n - lo.astype(np.float32))[:, ::-1].T
        layer[valid] = map_coordinates(crop, coords, order=1)
    layers[:, valid] = contrast(layers[:, valid])
    layers[:, ~valid] = 255
    side = 2 * HALF
    cols = min(32, len(groups))
    tiles = np.zeros((((len(groups) + cols - 1) // cols) * side, cols * side), np.uint8)
    for j, (x, y, z) in enumerate(left - lo):
        u, v = j % cols * side, j // cols * side
        tiles[v : v + side, u : u + side] = contrast(
            crop[z, y : y + side, x : x + side]
        )
    return layers, tiles, origins, valid


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def photo(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="WEBP", quality=88, method=3)
    return encode(buf.getvalue())


def page(key, mesh, points, volume, workers, target):
    points = np.asarray(points, dtype=int)
    groups = centres(points)
    layers, xy, origins, valid = sample_scan(mesh, groups, volume, workers)
    labels = np.zeros(mesh.shape[:2], "<u2")
    labels[points[:, 1], points[:, 0]] = points[:, 2]
    packed = mesh.astype("<f4").tobytes() + labels.tobytes()
    h, w = labels.shape
    payload = {
        "id": key,
        "h": h,
        "w": w,
        "side": 2 * HALF,
        "groups": groups,
        "origins": origins.tolist(),
        "offsets": OFFSETS,
        "layers": [photo(plane) for plane in layers],
        "xy": photo(xy),
        "mesh": encode(gzip.compress(packed, compresslevel=5, mtime=0)),
    }
    template = (HERE / "field.html").read_text(encoding="utf-8")
    terms = (HERE / "LICENSE").read_text(encoding="utf-8")
    terms = terms.replace(
        "2026 sqa2022",
        "2026 sqa2022\nCopyright (c) 2026 Samir Lerognon (Qualzz20) for ATLAS-15k",
    )
    template = template.replace("/*LICENSE*/", terms)
    content = template.replace(
        "/*EXPORT*/", (HERE / "segment.js").read_text(encoding="utf-8")
    )
    content = content.replace("/*DATA*/", json.dumps(payload, separators=(",", ":")))
    target.write_text(content, encoding="utf-8", newline="\n")
    return {
        "id": key,
        "gaps": len(groups),
        "vertices": len(points),
        "pixels": int(valid.sum()),
        "size": target.stat().st_size,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("chunks"))
    ap.add_argument("--patch", help="Build just one view by its ATLAS id")
    a = ap.parse_args()
    volume = Volume(SCAN, "PHerc0800", a.cache)
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as workers:
        for key, _, _, mesh, pts in datasets(a.shards, a.results):
            if pts and (not a.patch or key == a.patch):
                print(
                    page(key, mesh, pts, volume, workers, a.out / (key + ".html")),
                    flush=True,
                )


if __name__ == "__main__":
    main()
