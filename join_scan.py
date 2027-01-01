"""Bounded local reads from four registered, masked Zarr v2 CT arrays."""

import itertools
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from numcodecs import Blosc
from scipy.ndimage import map_coordinates

from join_sites import LEVEL
from prepare import HOST, SIDE, get
from rim import SCROLLS

VOLUMES = {
    "PHerc0139": "9.362um-1.2m-113keV",
    "PHerc1451": "2.399um-0.2m-78keV",
    "PHerc0332": "2.399um-0.2m-78keV",
    "PHercParis4": "2.400um-0.2m-78keV",
}
CODEC = Blosc(cname="lz4", clevel=3, shuffle=Blosc.NOSHUFFLE)


def url(scan):
    return f"{HOST}{scan}/volumes/{SCROLLS[scan][0]}-{VOLUMES[scan]}-masked.zarr/{LEVEL[scan]}"


def keys(low, high):
    """Inclusive XYZ boxes to the set of required ZYX blocks."""
    out = set()
    for a, b in zip(np.atleast_2d(low), np.atleast_2d(high), strict=True):
        out.update(
            itertools.product(
                *(
                    range(int(x) // SIDE, int(y) // SIDE + 1)
                    for x, y in zip(a[::-1], b[::-1], strict=True)
                )
            )
        )
    return out


def check_meta(meta):
    if (
        meta.get("zarr_format") != 2
        or meta["chunks"] != [SIDE] * 3
        or meta["dtype"] != "|u1"
        or (meta["compressor"] is not None and meta["compressor"]["id"] != "blosc")
        or meta["filters"]
        or meta["order"] != "C"
        or meta["dimension_separator"] != "/"
        or meta["fill_value"] != 0
    ):
        raise ValueError("Unexpected CT storage")


def fetch(cache, scan, needed, workers, limit):
    origin = url(scan)
    meta = json.loads(get(origin + "/.zarray"))
    fetch_blocks(cache, scan, origin, meta, needed, workers, limit)


def fetch_blocks(cache, scan, origin, meta, needed, workers, limit):
    check_meta(meta)
    directory = cache / scan
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "origin.txt"
    if receipt.exists():
        if receipt.read_text().strip() != origin:
            raise ValueError("Conflicting volume")
    elif any(directory.iterdir()):
        raise ValueError("Choose an empty directory for a new scan")
    else:
        receipt.write_text(origin + "\n")
    queue = []
    for k in sorted(needed):
        if any(i < 0 or i * SIDE >= n for i, n in zip(k, meta["shape"], strict=True)):
            raise ValueError(f"Outside volume {k}")
        dest = directory / "_".join(map(str, k))
        if not dest.exists() and not dest.with_suffix(".fill").exists():
            queue.append((dest, k))
    size = len(queue) * SIDE**3
    print(scan, len(queue), "new blocks", size // 2**20, "MiB uncompressed", flush=True)
    if size > limit * 2**30 or size + 2**30 > shutil.disk_usage(directory).free:
        raise ValueError("Check disk budget before downloading")

    def save(job):
        dest, k = job
        try:
            raw = get(origin + "/" + "/".join(map(str, k)))
        except FileNotFoundError:
            dest.with_suffix(".fill").touch()
            return
        if meta["compressor"] is not None:
            raw = CODEC.decode(raw)
        if len(raw) != SIDE**3:
            raise ValueError("Short CT block")
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(CODEC.encode(raw))
        tmp.replace(dest)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(save, queue):
            pass


@lru_cache(maxsize=96)
def block(path):
    if path.with_suffix(".fill").exists():
        return np.zeros((SIDE,) * 3, dtype=np.uint8)
    buf = CODEC.decode(path.read_bytes())
    return np.frombuffer(buf, np.uint8).reshape((SIDE,) * 3)


def crop(cache, scan, lo, hi):
    """Inclusive integer XYZ coordinates. Missing files fail; known fill stays zero."""
    lo = np.array(lo, int)
    hi = np.array(hi, int)
    data = np.empty(tuple((hi - lo + 1)[::-1]), np.uint8)
    for key in keys(lo, hi):
        tile = block(Path(cache) / scan / "_".join(map(str, key)))
        off = np.array(key) * SIDE
        first = np.maximum(lo[::-1], off)
        last = np.minimum(hi[::-1] + 1, off + SIDE)

        def region(offset, first=first, last=last):
            return tuple(map(slice, first - offset, last - offset))

        data[region(lo[::-1])] = tile[region(off)]
    return data


def sample(volume, xyz, origin):
    p = np.moveaxis((xyz - origin)[..., ::-1], -1, 0)
    return map_coordinates(
        volume, p, order=1, output=np.float32, mode="constant", cval=0
    )
