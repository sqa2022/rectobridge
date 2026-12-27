"""Sample masked level-0 scans for a deterministic set of ATLAS strips."""

import argparse
import itertools
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import urllib3

from bridge import banks, bounds, frame, sample

RESERVED = {
    "PHerc0125",
    "PHerc0191",
    "PHerc0211",
    "PHerc0257",
    "PHerc0268",
    "PHerc0358",
    "PHerc0800",
    "PHerc0813",
    "PHerc0826",
    "PHerc1203",
    "PHerc1218",
    "PHerc1447",
    "PHerc1545",
}
HOST = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
POOL = urllib3.PoolManager(
    maxsize=10, timeout=urllib3.Timeout(connect=12, read=55), retries=2
)
SIDE = 128


def get(url):
    if not url.startswith(HOST) or not re.fullmatch(r"[\w.\-/]+", url[len(HOST) :]):
        raise ValueError("Expected a public Vesuvius CT URL")
    for i in range(3):
        resp = POOL.request("GET", url, redirect=False)
        if resp.status == 200:
            return resp.data
        if resp.status == 404:
            raise FileNotFoundError(f"{url}: HTTP 404")
        if resp.status < 500:
            break
        time.sleep(1 + i)
    raise OSError(f"{url}: HTTP {resp.status}")


class Volume:
    def __init__(self, url, scroll, cache):
        self.url = url
        self.cache = cache / scroll
        self.cache.mkdir(exist_ok=True, parents=True)
        source = self.cache / "origin.txt"
        if source.exists() and source.read_text() != url:
            raise ValueError("Use a new cache folder for another scan")
        source.write_text(url)
        path = self.cache / ".zarray"
        if not path.exists():
            path.write_bytes(get(url + "/.zarray"))
        meta = json.loads(path.read_bytes())
        spec = {
            "compressor": None,
            "chunks": [SIDE] * 3,
            "dimension_separator": "/",
            "dtype": "|u1",
            "order": "C",
            "zarr_format": 2,
            "filters": None,
        }
        if any(meta[k] != v for k, v in spec.items()):
            raise ValueError(f"Unsupported layout: {meta}")
        self.end = np.array(meta["shape"][::-1])
        self.fill = meta["fill_value"]
        if scroll in RESERVED:
            self.end[2] = (self.end[2] * 2 // 3) // SIDE * SIDE

    def read(self, ijk):
        x, y, z = ijk
        if min(ijk) < 0 or np.any(np.array(ijk) * SIDE >= self.end):
            raise ValueError("Outside the permitted CT extent")
        name = f"{z}/{y}/{x}"
        path = self.cache / name.replace("/", "_")
        if not path.exists():
            try:
                data = get(f"{self.url}/{name}")
            except FileNotFoundError:
                # Zarr v2 allows absent chunks. Only a 404 on an in-bounds
                # chunk with a defined fill value has this interpretation.
                if self.fill is None:
                    raise
                data = bytes([self.fill]) * SIDE**3
                path.with_suffix(".fill").write_text(str(self.fill))
            if len(data) != SIDE**3:
                raise ValueError("Incomplete CT chunk")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        return np.fromfile(path, dtype=np.uint8).reshape((SIDE,) * 3)

    def crop(self, lo, hi, workers):
        if np.any(lo < 0) or np.any(hi > self.end):
            return None
        start = lo // SIDE
        stop = (hi - 1) // SIDE + 1
        coords = list(
            itertools.product(*(range(i, j) for i, j in zip(start, stop, strict=True)))
        )
        if len(coords) > 48:
            raise ValueError("Implausibly large crop")
        a = np.empty((hi - lo)[::-1], np.uint8)
        for ijk, block in zip(coords, workers.map(self.read, coords), strict=True):
            zero = np.array(ijk) * SIDE
            start_xyz, stop_xyz = np.maximum(lo, zero), np.minimum(hi, zero + SIDE)

            def region(base, start_xyz=start_xyz, stop_xyz=stop_xyz):
                return tuple(
                    slice(i, j)
                    for i, j in zip(
                        (start_xyz - base)[::-1], (stop_xyz - base)[::-1], strict=True
                    )
                )

            a[region(lo)] = block[region(zero)]
        return a


def index(folder):
    files = sorted(folder.glob("*.json"))
    rows = [r for f in files for r in json.loads(f.read_bytes())]
    return sorted(rows, key=lambda r: (r["scroll"], r["rank"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strips", type=Path, default=Path("strips"))
    p.add_argument("--out", type=Path, default=Path("ribbons"))
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--scroll", nargs="+")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(a.workers) as workers:
        for name, rows in itertools.groupby(index(a.strips), key=lambda r: r["scroll"]):
            if a.scroll and name not in a.scroll:
                continue
            rows = list(rows)
            vol = Volume(rows[0]["scan"], name, a.cache)
            counter = 0
            for row in rows:
                if counter >= a.count:
                    break
                key = row["id"]
                dst = a.out / (key + ".npz")
                if dst.exists():
                    with np.load(dst) as cached:
                        if cached["image"].shape[1] != a.width + 16:
                            raise ValueError(
                                "Use a new output folder for another width"
                            )
                else:
                    grid = np.load(a.strips / (key + ".npy"))
                    _, centre, normal = frame(*banks(grid, a.width), a.width)
                    lo, hi = bounds(centre, normal)
                    region = vol.crop(lo, hi, workers)
                    if region is None:
                        print("out of bounds", key, flush=True)
                        continue
                    image = sample(region, lo, centre, normal)
                    np.savez(
                        dst,
                        image=image.astype(np.float16),
                        xyz=grid,
                        row=json.dumps(row),
                        low=lo,
                        high=hi,
                    )
                    print(
                        time.strftime("%H:%M:%S"),
                        row["split"],
                        key,
                        int(image.mean()),
                        flush=True,
                    )
                counter += 1


if __name__ == "__main__":
    main()
