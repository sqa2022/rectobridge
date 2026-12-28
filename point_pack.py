"""Build a portable point tracer, with eight examples or a local Zarr crop."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from growth_test import point_scores
from march import load
from point_cases import ROOT, Crops, cases
from point_compare import packed, previous
from scan import Local, Window

HERE = Path(__file__).parent


def encoded(b):
    return base64.b64encode(b).decode("ascii")


def block(name, volume, origin, seed, source):
    return {
        "name": name,
        "shape": list(map(int, volume.shape[::-1])),
        "data": encoded(volume.tobytes()),
        "origin": list(map(int, origin)),
        "seed": list(map(float, seed - origin)),
        "source": source,
    }


def examples(cache):
    crops = Crops(cache)
    weights = load()
    seen = set()
    with (ROOT / "point-trials.csv").open() as f:
        complete = {
            r["id"]: float(r["within2"])
            for r in csv.DictReader(f)
            if float(r["available"]) == 1.0
            and r["offset"] == "0"
            and r["method"] == "rings"
        }
    for r, xyz in cases():
        if r["scroll"] in seen or r["id"] not in complete:
            continue
        seed = xyz[24, 56]
        origin = np.rint(seed).astype(int) - 64
        v, mask = crops.read(r, origin)
        if not mask.all():
            raise ValueError(r["id"])
        seen.add(r["scroll"])
        item = block(r["scroll"], v, origin, seed, r["scan"] + " · " + r["id"])
        old = previous(weights, v, seed - origin)
        item["old"] = encoded(old.astype("<f4").tobytes())
        item["reference"] = encoded((xyz[4:45, 36:77] - origin).astype("<f4").tobytes())
        item["scores"] = [
            float(point_scores(xyz, seed, old + origin, 20)[2]),
            complete[r["id"]],
        ]
        yield item
    if len(seen) != 8:
        raise ValueError("Incomplete gallery")


def local(path, seed):
    p = np.array(seed, "f8")
    origin = np.rint(p).astype(int) - 64
    source = Local(path)
    if (origin < 0).any() or (origin + 129 > source.end).any():
        raise ValueError("Choose a seed at least 64 voxels inside the volume")
    w = Window(source, origin, origin + 129)
    v = w.crop(np.zeros(3, int), np.full(3, 129))
    return block("Local scan", v, origin, p, "Local uint8 Zarr crop")


def build(items, path):
    template = (HERE / "point.html").read_text(encoding="utf-8")
    data = json.dumps(items, separators=(",", ":")).replace("<", "\\u003c")
    weights = [encoded(packed(load(HERE / f))) for f in ("edge.npz", "point.npz")]
    values = {
        "TRACE": (HERE / "point_trace.js").read_text("utf-8"),
        "ZIP": (HERE / "segment.js").read_text("utf-8"),
        "LOGIC": (HERE / "point_ui.js").read_text("utf-8"),
        "LICENSE": (HERE / "LICENSE").read_text("utf-8"),
        "EDGE": weights[0],
        "SNAP": weights[1],
        "CASES": data,
    }
    for k, v in values.items():
        key = "__" + k + "__"
        if template.count(key) != 1:
            raise ValueError(key)
        template = template.replace(key, v)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(template)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cache", type=Path)
    g.add_argument("--zarr", type=Path)
    p.add_argument("--seed", nargs=3, type=float)
    a = p.parse_args()
    if bool(a.zarr) != bool(a.seed):
        p.error("Specify both --zarr and --seed X Y Z")
    items = (
        list(examples(a.cache))
        if a.cache
        else [local(a.zarr, a.seed)]
        if a.zarr
        else []
    )
    build(items, a.out)
