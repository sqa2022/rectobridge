"""Recreate and verify an exact M7 inventory, or fetch the pinned VOLUTA input."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from full_scan import REGIONS
from stitch_fetch import VOLUTA

HOST = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
INVENTORIES = {
    "139": (
        "PHerc0139",
        2,
        "dc11dea411599d56de644a0fb6bc24b50292f49b723d5cf41e1aa840e4ae24ad",
    ),
    "139-fine": (
        "PHerc0139",
        1,
        "e02d920cef64049edc67ec82b725e68f3e4f3ecb83bf3dfadd13d66a0582bbdb",
    ),
    "175A": (
        "PHerc0175A",
        2,
        "38b9a9b5ff9cc486a4409ccb974852d96fa09888d4729f9eba1c9ebe506fd549",
    ),
    "175B": (
        "PHerc0175B",
        2,
        "2cd28e03fe185fee37c9528fa34049845fa573c800d9b754c5d3b8988fe02d3d",
    ),
}


def inventory(prefix):
    query = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
    out = {}
    for _ in range(10):
        with urlopen(HOST + "?" + urlencode(query), timeout=45) as response:
            root = ET.fromstring(response.read(1_500_000))
        for element in root.findall("{*}Contents"):
            name = element.findtext("{*}Key")
            if not name.startswith(prefix):
                raise ValueError("Unexpected dataset")
            key = name[len(prefix) :]
            if key.startswith("."):
                continue
            z, y, x = map(int, key.split("/"))
            if (
                key != f"{z}/{y}/{x}"
                or not 0 <= min(z, y, x) <= max(z, y, x) < 256
                or key in out
            ):
                raise ValueError("Invalid coordinate")
            out[key] = [
                int(element.findtext("{*}Size")),
                element.findtext("{*}ETag").strip('"'),
            ]
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return out
        query["continuation-token"] = token
    raise ValueError("Too many pages")


def index(label, path, fetch):
    scroll, level, expected = INVENTORIES[label]
    scan = REGIONS[scroll]["scan"]
    prefix = f"{scroll}/representations/predictions/surfaces/{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr/{level}/"
    if path.is_file():
        records = json.loads(path.read_bytes())
    elif fetch:
        records = inventory(prefix)
    else:
        raise FileNotFoundError(path)
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if digest != expected:
        raise ValueError("M7 inventory differs from the benchmark snapshot")
    if not path.exists():
        with path.open("x") as f:
            json.dump(records, f, sort_keys=True)
    return prefix, records


def check(path, url, fetch, count=0, etag=None):
    existed = path.exists()
    if existed:
        data = path.read_bytes()
    elif fetch:
        with urlopen(url, timeout=60) as r:
            data = r.read((count or 8_000_000) + 1)
    else:
        raise FileNotFoundError(path)
    if etag:
        if (
            len(data) != count
            or hashlib.md5(data, usedforsecurity=False).hexdigest() != etag
        ):
            raise ValueError(f"Unexpected bytes for {path.name}")
    elif (
        not data
        or len(data) > 8_000_000
        or not data.startswith(
            {".tif": b"II", ".jpg": b"\xff\xd8", ".csv": b"window,turn,"}[path.suffix]
        )
    ):
        raise ValueError(f"Unexpected format for {path.name}")
    if not existed:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(data)


def entries(root, label, fetch):
    if label == "voluta":
        base = VOLUTA.removesuffix("turns/")
        yield root / "by_lot.csv", base + "by_lot.csv", fetch
        for i in range(1, 119):
            name = f"PHerc0139_t{i:03}"
            for part in ("x", "y", "z", "mark"):
                tail = f"turns/{name}/{part}.tif"
                yield root / tail, base + tail, fetch
            yield root / "ink" / (name + ".jpg"), base + "ink/" + name + ".jpg", fetch
    else:
        prefix, data = index(label, root / (label + ".json"), fetch)
        for k, (size, tag) in data.items():
            yield (
                root / label / k.replace("/", "_"),
                HOST + prefix + k,
                fetch,
                size,
                tag,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("label", choices=[*INVENTORIES, "voluta"])
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.fetch:
        a.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda v: check(*v), entries(a.root, a.label, a.fetch)))
