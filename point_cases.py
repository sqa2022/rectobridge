"""Prepare the single-seed benchmark from cached CT and ATLAS strips."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from edge_data import examples
from prepare import RESERVED, Volume

ROOT = Path(__file__).parent / "results"
RECORDS = ROOT / "point-cases.csv"
BLOCKS = ROOT / "point-blocks.csv"
TRUTH = ROOT / "point-grids.npz"


def keys(origin):
    yield from product(*[range(a // 128, (a + 128) // 128 + 1) for a in origin[::-1]])


def write(file, rows):
    with file.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make(strips, cache):
    found = {}
    grids = {}
    records = []
    for row in examples(strips):
        if row["split"] != "test":
            continue
        name = row["scroll"]
        source = cache / name
        if (source / "origin.txt").read_text() != row["scan"]:
            raise ValueError(name)
        end = json.loads((source / ".zarray").read_bytes())["shape"][0]
        if name in RESERVED:
            end = (end * 2 // 3) // 128 * 128
        g = np.load(strips / (row["id"] + ".npy"))
        grids[row["id"]] = g
        origin = np.rint(g[24, 56]).astype(int) - 64
        if origin[2] + 129 > end:
            raise ValueError("Outside the open CT region")
        records.append(
            {
                k: row[k]
                for k in ["scroll", "id", "scan", "rank", "axis", "y", "x", "voxel_um"]
            }
        )
        for z, y, x in keys(origin):
            f = source / f"{z}_{y}_{x}"
            if f.exists() and not f.with_suffix(".fill").exists() and f not in found:
                found[f] = {
                    "scroll": name,
                    "z": z,
                    "y": y,
                    "x": x,
                    "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                }
    write(RECORDS, records)
    write(BLOCKS, list(found.values()))
    with TRUTH.open("xb") as f:
        np.savez_compressed(f, **grids)


def cases():
    with RECORDS.open() as f:
        rows = list(csv.DictReader(f))
    with np.load(TRUTH) as grids:
        for row in rows:
            yield row, grids[row["id"]]


class Crops:
    def __init__(self, cache, fetch=False, blocks=BLOCKS):
        self.cache = cache
        self.fetch = fetch
        self.checked = set()
        with blocks.open() as f:
            self.expected = {
                (r["scroll"], int(r["z"]), int(r["y"]), int(r["x"])): r["sha256"]
                for r in csv.DictReader(f)
            }

    def read(self, row, origin):
        name = row["scroll"]
        out = np.zeros((129, 129, 129), "u1")
        mask = np.zeros_like(out, bool)
        for z, y, x in keys(origin):
            key = (name, z, y, x)
            if key not in self.expected:
                continue
            f = self.cache / name / f"{z}_{y}_{x}"
            if not f.exists() and self.fetch:
                Volume(row["scan"], name, self.cache).read((x, y, z))
            if key not in self.checked:
                if hashlib.sha256(f.read_bytes()).hexdigest() != self.expected[key]:
                    raise ValueError(f"Bad CT chunk {key}")
                self.checked.add(key)
            block = np.fromfile(f, "u1").reshape(128, 128, 128)
            offset = np.array([z, y, x]) * 128
            lower = np.maximum(offset, origin[::-1])
            upper = np.minimum(offset + 128, origin[::-1] + 129)
            dest = tuple(map(slice, lower - origin[::-1], upper - origin[::-1]))
            out[dest] = block[tuple(map(slice, lower - offset, upper - offset))]
            mask[dest] = True
        return out, mask


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strips", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    make(a.strips, a.cache)
