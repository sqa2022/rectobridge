"""Replay local sections from checked byte ranges of the two public CT scans."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).parent
HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SCANS = {"PHerc0139": "20260102150214", "PHerc1451": "20260319101107"}
SIZE = 128
AREA = SIZE**2


def ranges(path=ROOT / "results/fork_ranges.txt"):
    with path.open() as f:
        for line in f:
            digest, name = line.split()
            scroll, *numbers = name.split("-")
            level, z, y, x, a, b = map(int, numbers)
            if (
                scroll not in SCANS
                or level not in (1, 2)
                or min(z, y, x) < 0
                or not 0 <= a < b <= SIZE
            ):
                raise ValueError(f"Bad scan range {name}")
            yield digest, name, (scroll, level, z, y, x, a, b)


def check_one(dest, item, fetch):
    digest, name, (s, level, z, y, x, a, b) = item
    target = dest / name
    lo, hi = AREA * a, AREA * b
    if target.exists():
        if (
            target.stat().st_size != hi - lo
            or sha256(target.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Check the local CT range {name}")
        return
    if not fetch:
        raise FileNotFoundError(
            f"{target} is missing. Use --fetch to download the pinned sections"
        )
    url = (
        f"{HOST}/{s}/volumes/{SCANS[s]}-2.399um-0.2m-78keV-masked.zarr/"
        f"{level}/{z}/{y}/{x}"
    )
    req = Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
    with urlopen(req, timeout=35) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {lo}-{hi - 1}/{SIZE**3}"
        ):
            raise ValueError(f"Expected byte range at {url}")
        data = response.read(hi - lo + 1)
    if len(data) != hi - lo or sha256(data).hexdigest() != digest:
        raise ValueError(f"Incomplete or changed CT range {name}")
    with target.open("xb") as f:
        f.write(data)


def scan_index(dest, fetch=False):
    dest.mkdir(exist_ok=True, parents=True)
    items = list(ranges())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda item: check_one(dest, item, fetch), items))
    index = {}
    for _, name, (s, l, z, y, x, a, b) in items:
        for i in range(a, b):
            index[s, l, z * SIZE + i, y, x] = (dest / name, i - a)
    return index


@lru_cache(maxsize=32)
def block(path):
    return np.fromfile(path, dtype="u1").reshape(-1, SIZE, SIZE)


def sample(index, scroll, plane):
    """Assemble only the block faces touched by the interpolation stencil."""
    lo, hi = plane.bounds()
    box = np.zeros(tuple((hi - lo)[::-1]), dtype="u1")
    base = np.floor(plane.xyz.reshape(-1, 3)).astype(int)
    cells = set()
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        # A row of the volume contains fewer than 256 blocks.
        x, y, z = base.T
        ids = (x + a) // SIZE + 256 * ((y + b) // SIZE) + 65536 * z
        for num in np.unique(ids):
            k, xy = divmod(int(num), 65536)
            j, i = divmod(xy, 256)
            cells.add((i, j, k))
            if (
                plane.level == 2
            ):  # The axial stack has integer z and needs no upper neighbour.
                cells.add((i, j, k + 1))
    for i, j, k in cells:
        path, row = index[scroll, plane.level, k, j, i]
        origin = np.array([i, j]) * SIZE
        x0, y0 = np.maximum(origin, lo[:2])
        x1, y1 = np.minimum(origin + SIZE, hi[:2])
        u, v = origin
        box[k - lo[2], y0 - lo[1] : y1 - lo[1], x0 - lo[0] : x1 - lo[0]] = block(path)[
            row, y0 - v : y1 - v, x0 - u : x1 - u
        ]
    return plane.sample(box, lo)
