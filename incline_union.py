"""Check how many points the two tracing directions recover together."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bands import REGIONS
from extend_faces import Projector, assemble
from incline_blocks import automatic
from incline_region import mask
from incline_train import weights
from incline_transfer import select
from march_local import March
from mates import table
from prepare import index
from ray_check import Rays
from slab import sheets


def companion(archive, corner):
    """Include every longer chart touching the block and its halo."""
    low = np.asarray(corner) * 768 - 256
    high = low + 1280
    for origin, key, sheet in sheets(archive):
        g = sheet.xyz(origin)
        if ((g[..., 2] > 0) & (g >= low).all(2) & (g < high).all(2)).any():
            yield key, g


def trace(row, models, cache, strips, base, kernel, projector, cosine, stride=48):
    scroll = row["scroll"]
    corner, refs = select(strips, index(strips), row)
    origin, v = mask(row, cache, corner)
    model = weights(models / "band-2.npz")
    grids = [g for _, _, g in automatic(v, origin, model, kernel, stride)]
    local = Rays(refs, cosine=cosine)
    for g, _ in assemble(grids, projector):
        local.measure(g)
    long = Rays(refs, cosine=cosine)
    count = 0
    for _, g in companion(base / (scroll + ".zip"), corner):
        count += 1
        long.measure(g)
    return local, long, len(grids), count


def compare(row, models, cache, strips, base, kernel, projector):
    local, long, charts, count = trace(
        row, models, cache, strips, base, kernel, projector, np.cos(np.deg2rad(15))
    )
    return {
        "scroll": row["scroll"],
        "strips": len(local.ids),
        "n": len(local.best),
        "local_grids": charts,
        "companions": count,
        "local": int((local.best <= 3).sum()),
        "long": int((long.best <= 3).sum()),
        "together": int((np.minimum(local.best, long.best) <= 3).sum()),
        "local_one": int(local.single.sum()),
        "long_one": int(long.single.sum()),
        "together_one": int(np.maximum(local.single, long.single).sum()),
    }


def validate(scores, path):
    with path.open() as f:
        prior = next(csv.DictReader(f))
    if scores["scroll"] != prior["scroll"]:
        raise ValueError("Different scroll")
    for new, old in [
        ("strips", "strips"),
        ("n", "nodes"),
        ("local_grids", "charts"),
        ("local", "extended_at3"),
        ("local_one", "extended_single3"),
        ("long", "previous_at3"),
        ("long_one", "previous_single3"),
    ]:
        if scores[new] != int(prior[old]):
            raise ValueError(f"Different sample or inputs for {new}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "strips",
        "cache",
        "models",
        "base",
        "transfer",
        "dest",
        "march",
        "project",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--scroll",
        nargs="+",
        choices=[x for x in REGIONS if x != "PHerc0175A"],
        required=True,
    )
    a = parser.parse_args()
    torch.set_num_threads(2)
    kernel = March(a.march)
    projector = Projector(a.project)
    a.dest.mkdir(exist_ok=True, parents=True)
    for name in a.scroll:
        dest = a.dest / (name + ".csv")
        if dest.exists():
            raise FileExistsError(dest)
        result = compare(
            REGIONS[name], a.models, a.cache, a.strips, a.base, kernel, projector
        )
        validate(result, a.transfer / dest.name)
        table(dest, [result])
        print(result, flush=True)
