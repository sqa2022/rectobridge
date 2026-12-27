"""Fetch or verify only the assets used by the six repair windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from layers import SEGMENTS
from ripple import M7
from stitch_ct import LEVEL

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOLUTA = "https://raw.githubusercontent.com/AndreasHad04/pherc139-unrolled/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac/turns/"
FILES = Path(__file__).parent / "results" / "stitch_files.txt"


def source(name):
    kind, local = name.split("/", 1)
    if kind == "slices":
        z, y, x, a, b = map(int, local.split("-"))
        return f"{HOST}{LEVEL}/{z}/{y}/{x}", (a * 16384, b * 16384)
    if kind == "turns":
        return VOLUTA + local, None
    if kind == "m7":
        return M7 + "/" + local.replace("_", "/"), None
    if kind != "windings":
        raise ValueError(name)
    tag, file = local.split("/")
    seg = SEGMENTS[int(tag[-3:])]
    root = f"{HOST}PHerc0139/segments/{seg}/mesh/"
    return f"{root}{seg[:14]}-on-20250728140407-9.362um-t2.tifxyz/{file}", None


def verify(root, fetch=False):
    def check(line):
        digest, size, name = line.split()
        size = int(size)
        if ".." in name or "\\" in name or ":" in name or name.startswith("/"):
            raise ValueError(name)
        p = root / name
        url, span = source(name)
        if p.exists():
            if p.stat().st_size != size or sha256(p.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            return
        if not fetch:
            raise FileNotFoundError(p)
        headers = {}
        if span:
            a, b = span
            headers = {"Range": f"bytes={a}-{b - 1}"}
        if size:
            with urlopen(Request(url, headers=headers), timeout=45) as res:
                if span and (
                    res.status != 206
                    or res.headers.get("Content-Range") != f"bytes {a}-{b - 1}/2097152"
                ):
                    raise ValueError(f"Invalid CT range {name}")
                data = res.read(size + 1)
        else:
            data = b""
        if len(data) != size or sha256(data).hexdigest() != digest:
            raise ValueError(f"Source mismatch {name}")
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(data)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, FILES.read_text().splitlines()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    opts = p.parse_args()
    verify(opts.root, opts.fetch)
