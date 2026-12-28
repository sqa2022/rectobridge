"""Unwrap a raw local CT crop, render the largest supported sheet and optionally read ink."""

import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from leaves import interpolate, render
from point_cases import ROOT
from prepare import Volume
from radial import Kernels
from repair import write_mesh
from slab import STEP, save
from tissue import load, predict, prepare
from tissue_score import charts


def tiles(shape, side=72, margin=6):
    """Each retained voxel sees its full five-sample receptive radius."""
    for start in itertools.product(*(range(0, n, side) for n in shape)):
        start = np.array(start)
        lo = np.maximum(0, start - margin)
        end = np.minimum(shape, start + side)
        hi = np.minimum(shape, end + margin)
        yield (
            tuple(map(slice, lo, hi)),
            tuple(map(slice, start - lo, end - lo)),
            tuple(map(slice, start, end)),
        )


def likelihood(model, v):
    x = prepare(v)
    out = np.empty_like(x)
    for region, crop, dest in tiles(x.shape):
        out[dest] = predict(model, x[region])[crop]
    return out


def example(row, cache, fetch):
    shape = int(row["k"])
    start = np.array([row[k] for k in "zyx"], int)
    name = row["scroll"]
    with (ROOT / "direct-blocks.csv").open() as f:
        expected = {
            r["block"]: r["sha256"] for r in csv.DictReader(f) if r["scroll"] == name
        }
    vol = np.empty((shape * 128,) * 3, "u1")
    for corner in np.ndindex((shape,) * 3):
        key = start + corner
        block = "_".join(map(str, key))
        file = cache / name / block
        if not file.is_file() and fetch:
            Volume(row["url"], name, cache).read(key[::-1])
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[block]:
            raise ValueError(f"Incorrect source {name} {block}")
        vol[tuple(slice(i * 128, (i + 1) * 128) for i in corner)] = np.frombuffer(
            data, "u1"
        ).reshape((128,) * 3)
    meta = {"scroll": name, "scan": row["url"], "pitch": float(row["pitch"])}
    return vol, start * 128, meta


def run(v, start, meta, model, kernel, folder, reader=None, center=None):
    if (
        v.dtype != np.uint8
        or v.ndim != 3
        or min(v.shape) < 128
        or max(v.shape) > 512
        or any(n % 8 for n in v.shape)
    ):
        raise ValueError("Expected uint8 ZYX, sides 128 to 512 divisible by eight")
    if not np.isfinite(meta["pitch"]) or not 0 < meta["pitch"] <= 100:
        raise ValueError("Invalid voxel size")
    t = time.monotonic()
    folder.mkdir(exist_ok=False, parents=True)
    p = likelihood(model, v)
    items = charts(p, v[::2, ::2, ::2] > 0, meta["pitch"], kernel)
    if center is not None:
        from face import for_archive, inner_face

        local_xy = np.asarray(center) - np.asarray(start)[[2, 1]]
        meta = dict(meta, inner_center_xy=list(center))
        items = [inner_face(s, v, meta["pitch"], local_xy) for s in items]
    items.sort(key=lambda s: -s.area)
    archive = items
    if center is not None:
        archive = (for_archive(s, meta["pitch"]) for s in items)
    save(
        folder / "surfaces.zip",
        start,
        archive,
        dict(meta, model="tissue", threshold=0.14),
    )
    result = dict(
        **meta,
        origin_zyx=list(map(int, start)),
        shape=v.shape,
        charts=len(items),
        cm2=sum(s.area for s in items),
        sheet=None,
        pixels=0,
    )
    for i, s in enumerate(items):
        # Zero is a valid local Z, but a missing-value sentinel in TIFXYZ.
        # Shift the local mesh for interpolation, then shift it back for sampling.
        xyz = s.xyz((1, 0, 0))
        rows, cols = [np.arange((n - 1) * STEP + 1) / STEP for n in xyz.shape[:2]]
        points, normals, valid = interpolate(xyz, rows, cols)
        try:
            slab, ok = render(v, np.array([0, 0, 1]), points, normals, valid)
        except ValueError:
            continue
        if ok.sum() < 1024:
            continue
        write_mesh(folder / "surface.tifxyz", s.xyz(start), scale=1 / STEP)
        Image.fromarray(255 * ok.astype("u1")).save(folder / "support.png")
        Image.fromarray(slab[10]).save(folder / "texture.png")
        tifffile.imwrite(
            folder / "profiles.tif", slab, photometric="minisblack", metadata=None
        )
        result.update(sheet=i, area=s.area, pixels=int(ok.sum()), axis=s.axis)
        if reader is not None:
            from reader_v5 import find_direction, read_slab

            reverse, forward, backward = find_direction(
                reader, slab, samples=1, device="cpu"
            )
            ink, _ = read_slab(
                reader,
                slab,
                device="cpu",
                reverse=reverse,
                passes=1,
                batch_size=1,
                overlap=0.25,
            )
            ink[~ok] = 0
            Image.fromarray(np.rint(65535 * np.clip(ink, 0, 1)).astype("uint16")).save(
                folder / "ink.png"
            )
            result.update(
                reverse=bool(reverse), forward=float(forward), backward=float(backward)
            )
        break
    result["seconds"] = round(time.monotonic() - t, 2)
    (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(meta["scroll"], len(items), result["pixels"], result["seconds"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--example")
    choice.add_argument("--tiff", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--pitch", type=float, help="Voxel size in microns for a local TIFF")
    p.add_argument("--origin", type=int, nargs=3, metavar=("Z", "Y", "X"))
    p.add_argument(
        "--inner-center",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Follow the inner writing face around this scan center in global voxels",
    )
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--reader", type=Path, help="Optional Reader V5 weights")
    args = p.parse_args()
    torch.set_num_threads(4)
    model = load(ROOT / "tissue.npz")
    kernel = Kernels(args.library)
    reader = None
    if args.reader:
        from reader_v5 import load_reader

        if (
            hashlib.sha256(args.reader.read_bytes()).hexdigest()
            != "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826"
        ):
            raise ValueError("Expected published Reader V5 weights")
        reader = load_reader(args.reader, "cpu")
    if args.tiff:
        if (
            args.pitch is None
            or not args.origin
            or min(args.origin) < 0
            or args.origin[0] == 0
        ):
            p.error("Give --pitch and --origin Z Y X with positive Z")
        region = tifffile.imread(args.tiff)
        info = {"scroll": "local", "scan": "local", "pitch": args.pitch}
        run(
            region,
            np.asarray(args.origin),
            info,
            model,
            kernel,
            args.out,
            reader,
            args.inner_center,
        )
        return
    with (ROOT / "direct-cases.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if args.example in ("all", r["scroll"])]
    if not rows:
        p.error("Unknown scroll")
    for r in rows:
        run(
            *example(r, args.cache, args.fetch),
            model,
            kernel,
            args.out / r["scroll"],
            reader,
            args.inner_center,
        )


if __name__ == "__main__":
    main()
