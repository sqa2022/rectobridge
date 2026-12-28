"""Fetch only the pinned second layers, ink and published defect lists."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

from scan_inputs import TURNS
from stitch_fetch import VOLUTA


def listing(scroll, tree):
    prefix = re.escape(scroll) + r"_t[0-9]{3}"
    allowed = re.compile(
        rf"ink/{prefix}[bc]?\.jpg|second_layers/{prefix}[bc]/(?:[xyz]|mark)\.tif|by_lot\.csv"
    )
    for item in tree:
        if item["type"] == "blob" and allowed.fullmatch(item["path"]):
            yield item


def verify(data, item):
    header = b"blob %d\0" % len(data)
    if (
        len(data) != item["size"]
        or sha1(header + data, usedforsecurity=False).hexdigest() != item["sha"]
    ):
        raise ValueError("Changed source: " + item["path"])


def acquire(root, scroll, fetch):
    repo, rev = (
        TURNS[scroll] if scroll in TURNS else VOLUTA.rstrip("/").split("/")[-3:-1]
    )
    path = root / (scroll + "-full.json")
    if not path.exists() and fetch:
        root.mkdir(exist_ok=True, parents=True)
        url = f"https://api.github.com/repos/AndreasHad04/{repo}/git/trees/{rev}?recursive=1"
        with urlopen(url, timeout=45) as f:
            doc = json.load(f)
        if doc.get("truncated"):
            raise ValueError("Incomplete file listing")
        path.write_text(
            json.dumps([item for item in doc["tree"] if item["type"] == "blob"])
        )
    items = list(listing(scroll, json.loads(path.read_bytes())))
    if not items:
        raise ValueError("Missing inventory")

    def one(item):
        key = item["path"]
        f = root / scroll / key if key == "by_lot.csv" else root / key
        if f.exists() or not fetch:
            verify(f.read_bytes(), item)
            return
        url = f"https://raw.githubusercontent.com/AndreasHad04/{repo}/{rev}/{key}"
        with urlopen(url, timeout=45) as response:
            data = response.read()
        verify(data, item)
        f.parent.mkdir(exist_ok=True, parents=True)
        with f.open("xb") as stream:
            stream.write(data)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, items))
    return len(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    for sc in ["PHerc0139", *TURNS]:
        print(sc, acquire(a.root, sc, a.fetch))
