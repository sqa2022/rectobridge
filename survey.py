"""Unwrap a published M7 box and export its connected surfaces."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from prepare import HOST, get
from radial import Kernels, decode
from slab import export, save, unwrap

ROOT = Path(__file__).parent / "results"


def jobs(row, cache):
    prefix = (
        row["scroll"]
        + "/representations/predictions/surfaces/"
        + row["scan"]
        + "-surface-20260413222639-surface-m7-L0-th0.2.zarr/2"
    )
    if prefix != row["m7"] or not row["scroll"].isalnum() or not row["scan"].isdigit():
        raise ValueError("Invalid source")
    if row["blocks"] not in ([1, 4, 4], [3, 4, 4]) or min(row["zyx"]) < 0:
        raise ValueError("Unexpected extent")
    for offset in np.ndindex(*row["blocks"]):
        k = tuple(map(str, np.array(row["zyx"]) + offset))
        filename = cache / row["scroll"] / "_".join(k)
        yield offset, filename, prefix + "/" + "/".join(k)


def checksums(file):
    with file.open() as f:
        return {r["key"]: r["sha256"] for r in csv.DictReader(f)}


def volume(row, cache, expected, fetch=False):
    out = np.empty(tuple(np.array(row["blocks"]) * 192), "u1")
    for offset, path, key in jobs(row, cache):
        checksum = expected[key]
        if fetch and not path.exists():
            try:
                data = get(HOST + key)
            except FileNotFoundError:
                data = b""
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Unexpected response for {key}")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Bad block {key}")
        out[tuple(slice(i * 192, i * 192 + 192) for i in offset)] = decode(path)
    return out


def build(row, cache, dest, kernel, expected, fetch=False):
    start = time.monotonic()
    v = volume(row, cache, expected, fetch)
    parts = list(unwrap(v, row["pitch"], kernel))
    path = dest / (row["scroll"] + ".zip")
    info = save(path, np.array(row["zyx"]) * 768, parts, row)
    charts = info["sheets"]
    report = {
        "scroll": row["scroll"],
        "charts": len(charts),
        "vertices": sum(s["vertices"] for s in charts),
        "cm2": sum(s["cm2"] for s in charts),
        "large_cm2": sum(s["cm2"] for s in charts if s["cm2"] >= 0.3),
        "largest": max((s["cm2"] for s in charts), default=0),
        "seconds": round(time.monotonic() - start, 2),
    }
    print(report, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("trace")
    b.add_argument("scroll", help="Scroll ID or all")
    b.add_argument("cache", type=Path)
    b.add_argument("dest", type=Path)
    b.add_argument("--library", type=Path, required=True)
    b.add_argument("--fetch", action="store_true")
    b.add_argument("--boxes", type=Path, default=ROOT / "survey-boxes.json")
    e = sub.add_parser("export")
    e.add_argument("archive", type=Path)
    e.add_argument("dest", type=Path)
    e.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.cmd == "export":
        export(args.archive, args.dest, args.limit)
        return
    expected = checksums(ROOT / "survey-blocks.csv")
    kernel = Kernels(args.library)
    boxes = [
        b
        for b in json.loads(args.boxes.read_bytes())
        if args.scroll in (b["scroll"], "all")
    ]
    if not boxes:
        raise ValueError("Unknown scroll")
    args.dest.mkdir(exist_ok=True, parents=True)
    for row in boxes:
        build(row, args.cache, args.dest, kernel, expected, args.fetch)


if __name__ == "__main__":
    main()
