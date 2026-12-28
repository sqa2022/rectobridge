"""Choose the nearest triangle from the local patches and the long survey sheets."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bands import REGIONS
from incline_union import companion
from radial import credit
from radial_audit import Distances
from repair import read_mesh, write_mesh


def grids(region, survey, info):
    name = info["scroll"]
    if REGIONS[name]["scan"] != info["scan"]:
        raise ValueError("Different regional scan")
    with ZipFile(survey) as f:
        meta = json.loads(f.read("index.json"))
    if meta["source"]["scan"] != info["scan"] or meta["source"]["scroll"] != name:
        raise ValueError("Different survey scan")
    with np.load(region / "surfaces.npz", allow_pickle=False) as pack:
        for key in pack.files:
            yield key, pack[key]
    yield from companion(survey, info["block_xyz"])


def pick(region, survey, point, library, dest):
    info = json.loads((region / "region.json").read_text())
    point = np.asarray(point, dtype=float)
    delta = point - 768 * np.asarray(info["block_xyz"])
    if (
        point.shape != (3,)
        or not np.isfinite(point).all()
        or np.any((delta < 0) | (delta >= 768))
    ):
        raise ValueError("Select a point in the requested XYZ block")
    best = None
    with Distances(library, [point], limit=8) as near:
        for i, item in enumerate(grids(region, survey, info)):
            near.update(item[1], i)
            if near.nearest[0] == i:
                best = item
        if best is None:
            raise ValueError("No surface within eight voxels of the point")
        key, g = best
        distance = float(np.sqrt(near.d2[0]))
    source = dict(
        credit(),
        **info,
        grid=key,
        distance_voxels=distance,
        changes="Nearest M7 patch from inclined tracing and the survey.",
        training_reference="ATLAS-15k, Samir Lerognon, 2026 (MIT)",
    )
    write_mesh(dest, g, scale=1 / 8)
    (dest / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    loaded, _ = read_mesh(dest, native=False)
    if not np.array_equal(g, loaded):
        raise ValueError("TIFXYZ round trip differs")
    return key, distance


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("region", "survey", "library", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--point", nargs=3, type=float, required=True)
    args = p.parse_args()
    print(*pick(args.region, args.survey, args.point, args.library, args.dest))
