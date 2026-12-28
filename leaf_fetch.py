"""Verify the rays experiment inputs, optionally downloading missing files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from leaves import ROOT
from stitch_ct import LEVEL
from stitch_fetch import HOST, M7, VOLUTA


def source(name):
    if ".." in name or ":" in name or "\\" in name or name.startswith("/"):
        raise ValueError(name)
    kind, suffix = name.split("/", 1)
    if kind == "cache":
        return HOST + LEVEL + "/" + suffix.replace("_", "/")
    if kind == "m7":
        return M7 + "/" + suffix.replace("_", "/")
    if kind not in ("ink", "turns"):
        raise ValueError(kind)
    return VOLUTA.removesuffix("turns/") + name


def verify(root, fetch=False, manifest=ROOT / "leaf-inputs.txt"):
    def check(entry):
        expected, length, name = entry.split()
        count = int(length)
        url = source(name)
        f = root / name
        if f.exists():
            if (
                f.stat().st_size != count
                or sha256(f.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(name)
            return
        if not fetch:
            raise FileNotFoundError(f)
        with urlopen(url, timeout=45) as stream:
            block = stream.read(count + 1)
        if len(block) != count or sha256(block).hexdigest() != expected:
            raise ValueError(f"Unexpected data for {name}")
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as handle:
            handle.write(block)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, manifest.read_text().splitlines()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--manifest", type=Path, default=ROOT / "leaf-inputs.txt")
    args = p.parse_args()
    verify(args.root, args.fetch, args.manifest)
