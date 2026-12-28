"""Trace M7 masks with short, independently supported rim extensions."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import convolve

from prepare import HOST, get
from radial import Kernels, decode
from slab import consolidate, export, pieces, save, trace
from survey import ROOT, checksums


def extend(sheet, v, pitch, minimum, scale=2):
    """Extrapolate the interior slopes, then look for nearby support on a new ray."""
    if scale not in (2, 4):
        raise ValueError("Expected a level-one or level-two mask")
    stride = 8 // scale
    field = sheet.depth
    row = sheet.row
    col = sheet.column
    a = sheet.axis
    top, left = int(row > 0), int(col > 0)
    bottom = int(row + len(field) < len(v) // stride)
    right = int(col + field.shape[1] < v.shape[1 + a] // stride)
    f = np.pad(field, ((top, bottom), (left, right)))
    row -= top
    col -= left
    seen = f > 0
    count = convolve(seen.astype("u1"), np.ones((3, 3), "u1"), mode="constant")
    y, x = np.nonzero((~seen) & (count >= 2))
    if not len(y):
        return [sheet] if sheet.area >= minimum else []
    dy = np.array([-1, 1, 0, 0, -1, 1, -1, 1])
    dx = np.array([0, 0, -1, 1, -1, -1, 1, 1])
    pad = np.pad(f, 2)

    def neighbor(n):
        return pad[y[:, None] + 2 + dy * n, x[:, None] + 2 + dx * n]

    first, second = neighbor(1), neighbor(2)
    slope = (first > 0) & (second > 0) & (abs(first - second) < 14)
    support = slope.sum(1)
    prior = ((2 * first - second) * slope).sum(1) / np.maximum(support, 1)
    agree = (abs(prior[:, None] - first) < 16) | (first == 0)
    valid = agree.all(1) & (support > 0)
    y, x = y[valid], x[valid]
    if not len(y):
        return [sheet] if sheet.area >= minimum else []
    prior = prior[valid]
    axis = v.swapaxes(1, 2) if a else v
    k = np.rint(prior / scale).astype(int)[:, None] + np.arange(-4, 5)
    valid = (k > 0) & (k < axis.shape[-1])
    active = (
        axis[
            (y[:, None] + row) * stride,
            (x[:, None] + col) * stride,
            k.clip(0, axis.shape[-1] - 1),
        ].astype(bool)
        & valid
    )
    score = np.where(active, abs(scale * k - prior[:, None]), 1000.0)
    hit = score.min(1) <= 4
    nearest = score.argmin(1)
    close = (abs(k - k[np.arange(len(k)), nearest, None]) <= 4 // scale) & active
    obs = (scale * k * close).sum(1) / close.sum(1).clip(1)
    f[y[hit], x[hit]] = np.clip(
        (prior[hit] + obs[hit]) / 2, 1, scale * axis.shape[-1] - 1
    )
    return list(pieces(np.where(f > 0, f, np.nan), row, col, a, pitch, minimum))


def surface(v, kernel, pitch, steps=4, *, scale=2, minimum=0.3):
    if not 0 <= steps <= 4:
        raise ValueError("Use zero to four steps")
    if scale not in (2, 4) or not 0 < minimum <= 100:
        raise ValueError("Check mask scale and area threshold")
    seed = min(minimum, 0.14) if steps else minimum
    items = []
    for a in range(2):
        parts = list(trace(v, a, pitch, kernel, seed, 110, scale))
        for i in range(steps):
            new = []
            for part in parts:
                new.extend(
                    extend(part, v, pitch, minimum if i + 1 == steps else seed, scale)
                )
            parts = new
        items.extend(parts)
    return list(consolidate(items, np.array(v.shape) * scale // 4, pitch, minimum))


class Inputs:
    def __init__(self, root, fetch=False):
        self.root = root
        self.fetch = fetch
        self.expected = checksums(ROOT / "box-inputs.csv")

    def file(self, key):
        digest = self.expected[key]
        dest = self.root / key
        if self.fetch and not dest.exists():
            try:
                data = get(HOST + key)
            except FileNotFoundError:
                data = b""
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected response for {key}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source differs from manifest at {key}")
        return dest

    def reference(self, b):
        files = [self.file(b["mesh"] + "/" + axis + ".tif") for axis in "xyz"]
        return files[0].parent

    def mask(self, b):
        # Most inputs are at level one. The older W028 and W039 sweeps also
        # used decimated level-zero bricks where these had already been cached.
        prefix = (
            b["scroll"]
            + "/representations/predictions/surfaces/"
            + b["scan"]
            + "-surface-20260413222639-surface-m7-L0-th0.2.zarr/"
        )
        lo = np.array(b["origin_zyx"]) // 2
        hi = lo + np.array(b["size_zyx"]) // 2
        limit = np.minimum(hi, b.get("l1_shape", hi))
        out = np.zeros(hi - lo, "u1")
        for idx in itertools.product(
            *(range(a // 192, (u + 191) // 192) for a, u in zip(lo, limit, strict=True))
        ):
            key = prefix + "1/" + "/".join(map(str, idx))
            chunk = decode(self.file(key)) if key in self.expected else None
            for off in np.ndindex(2, 2, 2):
                k = 2 * np.array(idx) + off
                corner = k * 96
                start = np.maximum(corner, lo)
                end = np.minimum(corner + 96, limit)
                if (end <= start).any():
                    continue
                native = prefix + "0/" + "/".join(map(str, k))
                if native in self.expected:
                    src = decode(self.file(native))[::2, ::2, ::2]
                    origin = corner
                else:
                    if chunk is None:
                        raise ValueError("Incomplete input set")
                    src = chunk
                    origin = np.array(idx) * 192
                out[tuple(map(slice, start - lo, end - lo))] = src[
                    tuple(map(slice, start - origin, end - origin))
                ]
        return out


def benchmark(folder, ref, archive, b):
    sys.path.insert(0, str(folder.resolve(strict=True)))
    import evaluate

    if Path(evaluate.__file__).resolve() != (folder / "evaluate.py").resolve():
        raise ImportError("Unexpected benchmark module")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "charts"
        export(archive, dest)
        paths = sorted(dest.glob("*.tifxyz"))
        result = evaluate.evaluate(
            ref, paths, b["origin_zyx"], b["size_zyx"], b["voxel_um"]
        )
        for row in result["pieces"]:
            row["mesh"] = Path(row["mesh"]).name
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number", type=int, choices=range(5))
    cli.add_argument("cache", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--library", type=Path)
    cli.add_argument(
        "--benchmark",
        type=Path,
        help="Score the archive with a local AllSheets benchmark checkout",
    )
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--steps", type=int, default=4)
    args = cli.parse_args()
    b = json.loads((ROOT / "box-locations.json").read_bytes())[args.number]
    data = Inputs(args.cache, args.fetch)
    if args.library:
        volume = data.mask(b)
        charts = surface(volume, Kernels(args.library), b["voxel_um"], args.steps)
        meta = save(
            args.archive, b["origin_zyx"], charts, dict(b, level=1, steps=args.steps)
        )
        print("charts", len(meta["sheets"]), flush=True)
    if args.benchmark:
        result = benchmark(args.benchmark, data.reference(b), args.archive, b)
        print(json.dumps(result, indent=2))
    elif not args.library:
        cli.error("Provide --library to trace or --benchmark to score")


if __name__ == "__main__":
    main()
