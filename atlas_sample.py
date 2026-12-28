"""Choose one flat CT field per scan from mesh geometry alone."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import uniform_filter

from bands import REGIONS
from flat_scan import addresses, from_blocks, surface
from prepare import HOST, get
from radial import sheets

SIZE = 448
SCANS = (
    "0139",
    "0175A",
    "0175B",
    "0846A",
    "0490B",
    "0358",
    "0814",
    "1203",
    "1545",
    "0211",
    "0841",
)


def volume(code):
    item = REGIONS["PHerc" + code]
    energy = 116 if item["pitch"] == 8.64 else 113
    return f"PHerc{code}/volumes/{item['scan']}-{item['pitch']:.3f}um-1.2m-{energy}keV-masked.zarr/0"


def centre(grid, patch, side=SIZE):
    good = patch.radius > 0
    r = np.median(patch.radius[good]) / 8
    width = max(2, round(side * grid.angles / (2 * np.pi * r)))
    height = max(2, round(side / grid.dz))
    score = uniform_filter(good.astype(float), (height, width), mode="constant")
    # Break numerical ties by distance to the chart centre, then row order.
    y, x = np.nonzero(good & (score >= score[good].max() - 1e-9))
    k = np.argmin((y - (len(good) - 1) / 2) ** 2 + (x - (good.shape[1] - 1) / 2) ** 2)
    return float(score[y[k], x[k]]), int(y[k]), int(x[k])


def choose(scan, point):
    charts = sheets(scan / "linked.zip", allow_strips=True)
    if point is not None:
        index, y, x = point
        if min(point) < 0:
            raise ValueError("Negative chart or location")
        chart = next(islice(charts, index, index + 1), None)
        if chart is None:
            raise ValueError("Unknown chart")
        grid, meta, patch = chart
        h, w = patch.radius.shape
        if y >= h or x >= w or not patch.radius[y, x]:
            raise ValueError("Unsupported chart location")
        return index, y, x, grid, meta, patch
    choices = []
    for i, (grid, meta, patch) in enumerate(islice(charts, 12)):
        s, y, x = centre(grid, patch)
        choices.append((round(s, 8), -i, y, x, grid, meta, patch))
    _, neg, y, x, grid, meta, patch = max(choices, key=lambda v: v[:2])
    return -neg, y, x, grid, meta, patch


def select(scan, point=None):
    """Inspect a fixed prefix of the area-ranked charts before reading CT."""
    chart, y, x, grid, meta, patch = choose(scan, point)
    with ZipFile(scan / "atlas.zip") as archive:
        index = json.loads(archive.read("atlas.json"))
        rec = index["charts"][chart]
        if rec["file"] != meta["name"] + ".f64" or rec["index"] != chart:
            raise ValueError("Mismatched chart and atlas")
        uv = np.frombuffer(archive.read(rec["file"]), "<f8").reshape(
            2, rec["height"], rec["width"]
        )
        coords, inside = addresses(uv, index["step"], (y, x), (SIZE, SIZE))
    p, n, hit = surface(patch, grid, coords, inside)
    return {"chart": chart, "row": y, "column": x}, p, n, hit


def bricks(p, n, hit):
    """Bound the 128-cubes needed by trilinear stencils at offsets −10…10."""
    if not hit.any():
        raise ValueError("No supported location")
    q = p[hit]
    a = n[hit]
    # The box of each normal segment covers every sampled depth.
    lo = np.floor((q - 10 * abs(a)) / 128).astype("i4")
    hi = np.floor((q + 10 * abs(a) + 1) / 128).astype("i4")
    if lo.min() < 0 or hi.max() >= 256:
        raise ValueError("Invalid voxel coordinates")
    keys = set()
    for offset in np.ndindex(2, 2, 2):
        b = np.where(offset, hi, lo)
        keys.update(np.unique((b[:, 2] * 256 + b[:, 1]) * 256 + b[:, 0]).tolist())
    if len(keys) > 68:
        raise ValueError("Field exceeds the block budget")
    return sorted((i // 65536, (i // 256) % 256, i % 256) for i in keys)


def acquire(code, keys, cache, fetch):
    path = cache / ("PHerc" + code)
    if fetch:
        path.mkdir(parents=True, exist_ok=True)

    def block(k):
        dest = path / "_".join(map(str, k))
        if dest.is_file():
            data = dest.read_bytes()
        elif fetch:
            try:
                data = get(HOST + volume(code) + "/" + "/".join(map(str, k)))
            except FileNotFoundError:
                # Masked scans can omit blocks. Never treat their fill as CT.
                return "absent " + code + "/" + dest.name
            if len(data) != 128**3:
                raise ValueError("Incomplete CT block")
            with dest.open("xb") as f:
                f.write(data)
        else:
            raise FileNotFoundError(dest)
        if len(data) != 128**3 or dest.with_suffix(".fill").exists():
            raise ValueError(f"Invalid block {dest}")
        return hashlib.sha256(data).hexdigest() + " " + code + "/" + dest.name

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(block, keys))


def run(code, scan, cache, out, fetch, point=None):
    with ZipFile(scan / "linked.zip") as z:
        actual = json.loads(z.read("index.json"))["source"]["scan"].split()[0]
    if actual != "PHerc" + code:
        raise ValueError("Wrong scan for this chart")
    if (out / (code + ".npz")).exists():
        raise FileExistsError("Use a new output directory")
    meta, p, n, hit = select(scan, point)
    keys = bricks(p, n, hit)
    print(code, meta, len(keys), "blocks", int(hit.sum()), flush=True)
    lst = acquire(code, keys, cache, fetch)
    slab, ok = from_blocks(cache / ("PHerc" + code), p, n, hit)
    if not ok.any():
        raise ValueError("No complete CT profiles")
    out.mkdir(parents=True, exist_ok=True)
    with (out / (code + ".npz")).open("xb") as f:
        np.savez_compressed(
            f, **meta, xyz=np.where(ok[..., None], p, -1), normal=n, valid=ok, slab=slab
        )
    (out / (code + ".txt")).write_text("\n".join(lst) + "\n")
    print(code, "complete profiles", int(ok.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=SCANS)
    for key in ("scan", "cache", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--point", nargs=3, type=int, metavar=("CHART", "ROW", "COL"))
    a = parser.parse_args()
    run(a.code, a.scan, a.cache, a.out, a.fetch, a.point)
