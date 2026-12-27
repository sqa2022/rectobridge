"""Package a lattice reconstruction, CT sections and a correction editor for offline use."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from field import HERE, SCAN, encode, photo
from front import angles
from prepare import Volume
from review import contrast
from scan import Local, Window
from trace_plates import read_ct
from unroll import pixels

HALF = 68
DEPTH = 18


def views(source, grid, centres):
    xy = []
    for pos in centres:
        origin = np.rint(pos).astype(int) - [HALF, HALF, 0]
        bounds = np.array([2 * HALF, 2 * HALF, 1])
        cut = Window(source, origin, origin + bounds + [0, 0, 1])
        if not np.array_equal(cut.origin, origin):
            raise ValueError("XY cut exceeds scan bounds")
        xy.append(cut.crop(np.zeros(3, int), bounds)[0])
    xyz = grid.reshape(-1, 3)
    normal = angles(grid, np.ones(grid.shape[:2], bool))
    layers = []
    # The frontal profile uses the normal of the *proposal*, before any edits.
    for offset in np.array_split(np.arange(-DEPTH, DEPTH + 1, dtype=np.float32), 5):
        q = xyz[:, None] + normal[:, None] * offset[None, :, None]
        layers.append(read_ct(source, q.reshape(-1, 3)).reshape(len(xyz), -1))
    volume = np.concatenate(layers, axis=1).reshape(*grid.shape[:2], -1)
    return contrast(np.stack(xy)), contrast(volume), normal


def packed(arr):
    return encode(gzip.compress(arr.astype("<f4").tobytes(), compresslevel=5, mtime=0))


def make(source, name, methods, stride, target):
    grid = methods["drape"]
    h, w = grid.shape[:2]
    if max(h, w) > 513 or min(h, w) < 5:
        raise ValueError("Choose a complete grid up to 513 by 513 vertices")
    sites = np.array(
        [
            (y, x)
            for y in range(stride // 2, h, stride)
            for x in range(stride // 2, w, stride)
        ],
        int,
    )
    centres = grid[sites[:, 0], sites[:, 1]]
    sections, slab, normals = views(source, grid, centres)
    samples = []
    for mesh in methods.values():
        pts, _, valid = pixels(mesh)
        if not valid.all():
            raise ValueError("Use a complete fitted surface")
        samples.append(read_ct(source, pts.reshape(-1, 3)).reshape(pts.shape[:2]))
    levels = contrast(np.stack(samples))
    payload = {
        "id": name,
        "w": w,
        "h": h,
        "stride": stride,
        "half": HALF,
        "depth": DEPTH,
        "sites": sites.tolist(),
        "centres": np.rint(centres).astype(int).tolist(),
        "xy": [photo(x) for x in sections],
        "profiles": encode(gzip.compress(slab.tobytes(), mtime=0)),
        "normals": packed(normals),
        "surfaces": {
            label: {"mesh": packed(mesh), "image": photo(im)}
            for (label, mesh), im in zip(methods.items(), levels, strict=True)
        },
    }
    if "reference" in methods:
        keep = np.ones((h, w), bool)
        keep[::stride, ::stride] = False
        for label, mesh in methods.items():
            e = np.linalg.norm(mesh - methods["reference"], axis=-1)[keep]
            payload["surfaces"][label]["error"] = [
                float(e.mean()),
                float((e > 5).mean()),
            ]
    html = (HERE / "pin_review.html").read_text(encoding="utf-8")
    terms = (
        (HERE / "LICENSE")
        .read_text()
        .replace(
            "2026 sqa2022",
            "2026 sqa2022\nCopyright (c) 2026 Samir Lerognon (Qualzz20) for ATLAS-15k",
        )
    )
    html = html.replace("/*LICENSE*/", terms).replace(
        "/*EXPORT*/", (HERE / "segment.js").read_text()
    )
    data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    target.write_text(html.replace("/*DATA*/", data), encoding="utf-8", newline="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument("--volume", type=Path)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--id")
    args = p.parse_args()
    source = (
        Local(args.volume) if args.volume else Volume(SCAN, "PHerc0800", args.cache)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.work.glob("*.npz")):
        if args.id and args.id != path.stem:
            continue
        target = args.out / (path.stem + ".html")
        if target.exists():
            continue
        with np.load(path) as data:
            methods = {
                k: data[k] for k in ("spline", "drape", "reference") if k in data
            }
        make(source, path.stem, methods, args.stride, target)
        print(path.stem, target.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
