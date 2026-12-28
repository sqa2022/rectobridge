"""Small axial cuts at five published sites. Download just the missing uncompressed spans."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from stitch_ct import Raw
from stitch_fetch import source

# Native XYZ from the three W045/W046 bridges and two W047 transition reports.
SITES = (
    (3808, 2391, 4150),
    (3941, 2444, 4054),
    (4417, 3517, 3562),
    (4432, 3613, 3568),
    (4381, 3675, 3566),
)
HALF = 120
DEPTH = 6


def blocks():
    seen = set()
    for x, y, z in SITES:
        for j in range((y - HALF) // 128, (y + HALF) // 128 + 1):
            for i in range((x - HALF) // 128, (x + HALF) // 128 + 1):
                for k in range((z - DEPTH) // 128, (z + DEPTH) // 128 + 1):
                    a = max(0, z - DEPTH - 128 * k)
                    b = min(128, z + DEPTH + 1 - 128 * k)
                    key = k, j, i, a, b
                    if key not in seen:
                        yield key
                        seen.add(key)


def fetch(folder, cache=None, prior=None):
    folder.mkdir(parents=True, exist_ok=True)

    def check(key):
        k, j, i, a, b = key
        path = cache / f"{k}_{j}_{i}" if cache else None
        if path and path.is_file() and path.stat().st_size == 128**3:
            return
        if prior and all((128 * k + d, j, i) in prior.files for d in range(a, b)):
            return
        name = "-".join(map(str, key))
        local = folder / name
        if local.exists():
            if local.stat().st_size != (b - a) * 16384:
                raise ValueError(name)
            return
        url, (lo, hi) = source("slices/" + name)
        req = Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
        with urlopen(req, timeout=45) as r:
            if (
                r.status != 206
                or r.headers.get("Content-Range") != f"bytes {lo}-{hi - 1}/2097152"
            ):
                raise ValueError("Invalid CT response")
            data = r.read(hi - lo + 1)
        if len(data) != hi - lo:
            raise ValueError("Bad slice length")
        with local.open("xb") as f:
            f.write(data)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, blocks()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--prior", type=Path)
    a = p.parse_args()
    fetch(a.folder, a.cache, Raw(a.prior) if a.prior else None)
