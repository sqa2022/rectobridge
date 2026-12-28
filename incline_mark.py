"""Trace at one XYZ mark in a surveyed block, or replay all regional marks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from bands import REGIONS
from incline import SIDE, export, trace
from incline_region import mask
from incline_score import metric
from incline_train import weights
from incline_transfer import select
from march_local import March
from mates import table
from prepare import index
from slab import sheets
from tower_pick import using_marks


def window(v, origin, point):
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected one finite XYZ mark")
    start = np.rint((point - origin)[::-1] / 8).astype(int) * 2 - SIDE // 2
    if np.any(start < 0) or np.any(start + SIDE > v.shape):
        raise ValueError("Mark outside padded block")
    cut = v[tuple(slice(k, k + SIDE) for k in start)]
    return cut, origin + 4 * start[::-1]


def marked(v, origin, point, model, kernel):
    cut, offset = window(v, origin, point)
    return trace(kernel, model, cut, point, offset)


def compare(row, cache, model, kernel, strips, entries, survey, distance):
    name = row["scroll"]
    block, refs = select(strips, entries, row)
    pts = np.stack([np.load(strips / (key + ".npy"))[24, 56] for key, _, _ in refs])
    origin, v = mask(row, cache, block)
    old = (s.xyz(o) for o, _, s in sheets(survey / (name + ".zip")))
    ids, previous, _ = using_marks(distance, pts, old, refs)
    hits = []
    returned = 0
    for point, ref in zip(pts, refs, strict=True):
        mesh = marked(v, origin, point, model, kernel)
        returned += int(mesh is not None)
        hits.append((metric(ref, mesh) <= 3).sum())
    diff = np.array(hits) - previous
    return {
        "scroll": name,
        "strips": len(pts),
        "nodes": sum(len(p) for _, p, _ in refs),
        "nearest_returned": int((ids >= 0).sum()),
        "nearest": int(previous.sum()),
        "retrace_returned": returned,
        "retrace": int(sum(hits)),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "march", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--scroll", choices=REGIONS)
    p.add_argument("--point", nargs=3, type=float)
    p.add_argument(
        "--test", nargs=3, type=Path, metavar=("STRIPS", "SURVEY", "DISTANCE")
    )
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    torch.set_num_threads(2)
    net = weights(a.model)
    kernel = March(a.march)
    if a.point and a.scroll and not a.test:
        point = np.asarray(a.point)
        o, m = mask(REGIONS[a.scroll], a.cache, (point // 768).astype(int))
        export(a.dest, marked(m, o, point, net, kernel), a.scroll)
    elif a.test and not (a.point or a.scroll):
        strips, survey, distance = a.test
        entries = index(strips)
        results = []
        for s, row in REGIONS.items():
            if s != "PHerc0175A":
                report = compare(
                    row, a.cache, net, kernel, strips, entries, survey, distance
                )
                print(report, flush=True)
                results.append(report)
        table(a.dest, results)
    else:
        p.error("Supply --scroll and --point together, or --test")
