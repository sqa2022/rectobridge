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
from rim import SCROLLS
from stitch_fetch import VOLUTA

HOST = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
TURNS = {
    "PHerc1451": ("voluta-pherc1451", "b926fa287906ba117f06c21eef8a38290d62a9c5"),
    "PHerc0332": ("voluta-pherc0332", "3cf2f0377cf044476db9ae8b86ff27f280fe86d4"),
    "PHerc0842": ("voluta-pherc0842", "5398226ae8f5d75e7972330d6c18d78313467b4c"),
    "PHercParis4": ("voluta-paris4", "e253afbde5f20b1b3d7671ce8dfc0b8a8daa9324"),
}
INVENTORIES = {
    "0125": (
        "PHerc0125",
        2,
        "bbb1b6314584dc898e51fdc905da8ec49219a57db9cd674a58087bfa8f913713",
    ),
    "0191": (
        "PHerc0191",
        2,
        "113d31f0c64bc98aeedb4101a27d4a37407a11e5132f78458f5aca549831619c",
    ),
    "0257": (
        "PHerc0257",
        2,
        "f6215024f82a8b8a8019dda7a095985a07dcc120b1bcfaa6ce0e1bc4ef6e2405",
    ),
    "0268": (
        "PHerc0268",
        2,
        "fe43d4f25c446caa3c1b54c97a97a8d4aceb8e1e0744f230ff2f528d54b870bb",
    ),
    "0306B": (
        "PHerc0306B",
        2,
        "35476c62ff86ca973aec6091dd56cb29aa4472f6cb2ba4532e153ba1e52fba42",
    ),
    "0343": (
        "PHerc0343",
        2,
        "57f9ccf807e6b47520e0ec7f8174245c7574e74a6d3184d8e8ce8367a059e129",
    ),
    "0800": (
        "PHerc0800",
        2,
        "52eec7f34a48d4f9d50710510b9bb1f054972401c46443c28a95699b24b65903",
    ),
    "0813": (
        "PHerc0813",
        2,
        "7ea4cf3d6a889ae675cb8ce651c7ca3e621b5060df8b0eef0c2c581f6cbc9e92",
    ),
    "0826": (
        "PHerc0826",
        2,
        "b40bbc88ae720f05e8a7708281e4e571965e82777a9f3c2342a154c494dff795",
    ),
    "1218": (
        "PHerc1218",
        2,
        "f92d86f261153843a858b04498be9572f4dfcff461eee6d0e099a76809438dbd",
    ),
    "1447": (
        "PHerc1447",
        2,
        "d91c0f9dc072b0f07dbac76c448019c1084e5ad29d824a102f1e761e162d95d4",
    ),
    "1451-1": (
        "PHerc1451",
        1,
        "7af8a980bd8305dd531425475dd4c3dfcf7c76220aaab827edc089cf2824c3d3",
    ),
    "0332-1": (
        "PHerc0332",
        1,
        "c05df1136ca5abd3f9658757bd6861b4eb9577afe61dd1f55aebe70e4ebc613f",
    ),
    "0846A": (
        "PHerc0846A",
        2,
        "85a050483f16937a500d222ddbf4cc9512aee62fabe45dcb105f6e0266ca1e43",
    ),
    "0490B": (
        "PHerc0490B",
        2,
        "aabbb798e805845f08f1598e4558fd6e91678fee37f0e561eca276efc1371dbe",
    ),
    "0358": (
        "PHerc0358",
        2,
        "988c5ccbad58bcf09f593868540f3064ebeab6ea1260b19080f76987b3ef4e0d",
    ),
    "0814": (
        "PHerc0814",
        2,
        "c8a3fdfe379568b036d138527d03907bbf8583fd1c448b0b612ad03d012b2b87",
    ),
    "1203": (
        "PHerc1203",
        2,
        "1bc2f90d12fb2586d0de19cb22a4b3fb9af979759e6ebfb389a21505f887aa5f",
    ),
    "1545": (
        "PHerc1545",
        2,
        "09c1bd488f8914c43748f8258d0569cc00c7ec6d8a4dfc01f75a8dcb9b40e1da",
    ),
    "0211": (
        "PHerc0211",
        2,
        "92ef603f8f760ce5295da19f469b756857599e9c96f2c9d64ec98eb0b144e85d",
    ),
    "0841": (
        "PHerc0841",
        2,
        "5902467775f51c2712f363e95a6cccf3eafc0abcdd20e6562ed6e0223c73b180",
    ),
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
    if scroll in ("PHerc1451", "PHerc0332"):
        scan, source = SCROLLS[scroll][0], 2
    else:
        scan, source = REGIONS[scroll]["scan"], 0
    prefix = f"{scroll}/representations/predictions/surfaces/{scan}-surface-20260413222639-surface-m7-L{source}-th0.2.zarr/{level}/"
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
    if label in TURNS:
        repo, ref = TURNS[label]
        base = f"https://raw.githubusercontent.com/AndreasHad04/{repo}/{ref}/turns/"
        for i in SCROLLS[label][3]:
            for part in ("x", "y", "z", "mark"):
                tail = f"{label}_t{i:03}/{part}.tif"
                yield root / tail, base + tail, fetch
    elif label == "voluta":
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
    p.add_argument("label", choices=[*INVENTORIES, "voluta", *TURNS])
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.fetch:
        a.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda v: check(*v), entries(a.root, a.label, a.fetch)))
