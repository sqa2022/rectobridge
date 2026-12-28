"""Evaluate automatic tracing on the survey boxes outside the training scroll."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from extend_faces import Projector, assemble
from face_audit import seam
from incline_blocks import automatic
from incline_region import mask
from incline_train import weights
from march_local import March
from mates import table
from prepare import index
from ray_check import Rays
from slab import sheets
from slab_score import references
from survey import ROOT


def select(strips, entries, row):
    """Choose one block by ATLAS mark density before loading any predictions."""
    lo = np.asarray(row["zyx"])[::-1] * 768
    refs = [(key, p + lo, n) for key, p, n in references(strips, entries, row)]
    if not refs:
        raise ValueError("No reference strips in box")
    marks = np.stack([np.load(strips / (key + ".npy"))[24, 56] for key, _, _ in refs])
    corners, ids, count = np.unique(
        (marks // 768).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    k = int(count.argmax())
    return corners[k], [refs[i] for i in np.flatnonzero(ids == k)]


def evaluate(row, refs, models, corner, cache, kernel, proj, baseline, stride):
    scroll = row["scroll"]
    origin, v = mask(row, cache, corner)
    net = weights(models / "band-2.npz")
    grids = [g for _, _, g in automatic(v, origin, net, kernel, stride)]
    if not grids:
        raise ValueError("No grids found")
    print(scroll, "pieces", len(grids), flush=True)
    before, traced, grown = [
        Rays(refs, cosine=np.cos(np.deg2rad(15))) for _ in range(3)
    ]
    for start, _, sheet in sheets(baseline / (scroll + ".zip")):
        g = sheet.xyz(start)
        before.measure(g)
    total = added = 0
    for mesh, log in assemble(grids, proj):
        g = grids[log["index"]]
        if log["added"]:
            s = seam(g, mesh)
            if not len(s) or not np.all((s >= 7.99) & (s <= 11.32)):
                raise ValueError("Invalid seam")
            total += 1
            added += log["added"]
        traced.measure(g)
        grown.measure(mesh)
    raw = list(before.results())
    base = list(traced.results())
    out = list(grown.results())
    for method in (raw, base, out):
        if [r["id"] for r in method] != [r[0] for r in refs]:
            raise ValueError("Reference order differs")
    scores = {
        "scroll": scroll,
        "strips": len(refs),
        "nodes": len(refs) * 336,
        "charts": len(grids),
        "grown": total,
        "added": added,
    }
    for name, results in [("previous", raw), ("traced", base), ("extended", out)]:
        for k in ("at2", "at3", "at6", "single3"):
            scores[name + "_" + k] = sum(r[k] for r in results)
    for key in ("at3", "single3"):
        hits = np.array([r[key] for r in out])
        for tag, ref in [("previous", raw), ("traced", base)]:
            diff = hits - np.array([r[key] for r in ref])
            scores[tag + "_" + key + "_wins"] = int((diff > 0).sum())
            scores[tag + "_" + key + "_losses"] = int((diff < 0).sum())
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("strips", "cache", "models", "baseline", "dest", "march", "project"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--scroll", nargs="+")
    parser.add_argument("--stride", type=int, default=48)
    a = parser.parse_args()
    torch.set_num_threads(2)
    specs = json.loads((ROOT / "survey-boxes.json").read_text())
    entries = index(a.strips)
    kernel = March(a.march)
    proj = Projector(a.project)
    a.dest.mkdir(exist_ok=True, parents=True)
    for row in specs:
        scroll = row["scroll"]
        if scroll == "PHerc0175A" or (a.scroll and scroll not in a.scroll):
            continue
        out = a.dest / (scroll + ".csv")
        if out.exists():
            raise FileExistsError(out)
        t0 = time.monotonic()
        corner, refs = select(a.strips, entries, row)
        print(scroll, corner, len(refs), flush=True)
        stats = evaluate(
            row, refs, a.models, corner, a.cache, kernel, proj, a.baseline, a.stride
        )
        table(out, [stats])
        print(
            "score",
            scroll,
            stats["previous_at3"],
            stats["extended_at3"],
            stats["nodes"],
            round(time.monotonic() - t0, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
