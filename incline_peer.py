"""Compare the same strips with First-pass Sheets using the survey's original ray test."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bands import REGIONS
from extend_faces import Projector
from incline_union import trace
from march_local import March
from mates import table
from ray_check import LINKS

SCROLLS = [s for s in LINKS if s != "PHerc0175A"]


def matched(rows, keys, stride):
    lookup = {r["id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate reference")
    selected = [lookup[k] for k in keys]
    if any(int(r["n"]) != stride for r in selected):
        raise ValueError("Different probe count")
    return np.array([[int(r[k]) for k in ("at3", "single3")] for r in selected])


def comparison(scroll, rows, local, long):
    if local.ids != long.ids:
        raise ValueError("Different reference order")
    reference = matched(rows, local.ids, local.stride)
    out = {"scroll": scroll, "strips": len(local.ids), "n": len(local.best)}
    for i, name in enumerate(["any", "one"]):
        target = reference[:, i]
        out["first_" + name] = int(target.sum())
        for method, rays in [("local", local), ("together", None)]:
            if i == 0:
                dist = np.minimum(local.best, long.best) if rays is None else rays.best
                score = (dist.reshape(-1, local.stride) <= 3).sum(1)
            else:
                score = (
                    np.maximum(local.single, long.single)
                    if rays is None
                    else rays.single
                )
            key = method + "_" + name
            out[key] = int(score.sum())
            out[key + "_wins"] = int((score > target).sum())
            out[key + "_losses"] = int((score < target).sum())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "strips",
        "cache",
        "models",
        "survey",
        "reference",
        "dest",
        "march",
        "project",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--scroll", nargs="+", choices=SCROLLS, default=SCROLLS)
    p.add_argument("--stride", type=int, default=48)
    args = p.parse_args()
    torch.set_num_threads(2)
    kernel = March(args.march)
    proj = Projector(args.project)
    with args.reference.open() as f:
        reference = list(csv.DictReader(f))
    args.dest.mkdir(exist_ok=True, parents=True)
    for s in args.scroll:
        dest = args.dest / (s + ".csv")
        if dest.exists():
            raise FileExistsError(dest)
        local, long, _, _ = trace(
            REGIONS[s],
            args.models,
            args.cache,
            args.strips,
            args.survey,
            kernel,
            proj,
            0.85,
            args.stride,
        )
        result = comparison(s, reference, local, long)
        table(dest, [result])
        print(result, flush=True)
