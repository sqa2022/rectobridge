"""Return the closest continuous patch at a mark. Test the rest of that sheet."""

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np

from band_score import public_grids
from cross_band import charts
from mates import table
from radial import credit
from radial_audit import Distances
from ray_check import Rays
from repair import write_mesh
from tower_score import PANELS, core_sheets, panel, surfaces


def sources(tower, core, tiles):
    yield from surfaces(tower)
    yield from (s.xyz(o) for o, _, s in core_sheets(core))
    yield from charts(tiles, "PHerc0175A")


def using_marks(lib, marks, grids, refs=None):
    """Only the click coordinates reach the distance index. Regrade each replacement."""
    if refs is not None and len(marks) != len(refs):
        raise ValueError("Different number of references and marks")
    if refs is None and len(marks) != 1:
        raise ValueError("Use one export point")
    counts = np.zeros(len(marks), int)
    chosen = None
    with Distances(lib, marks, limit=8) as nearest:
        for i, xyz in enumerate(grids):
            nearest.update(xyz, i)
            hit = np.flatnonzero(nearest.nearest == i)
            if not len(hit):
                continue
            if refs is None:
                chosen = xyz
            else:
                test = Rays([refs[j] for j in hit], cosine=np.cos(np.deg2rad(15)))
                test.measure(xyz)
                counts[hit] = test.single
        return nearest.nearest.copy(), counts, chosen


def export(dest, grid, i):
    if grid is None:
        raise ValueError("No mesh within eight voxels of the click")
    write_mesh(dest, grid, scale=1 / 8)
    meta = dict(
        credit(),
        scan="PHerc0175A 20250521115057",
        grid=int(i),
        changes="Nearest connected PHerc0175A grid from radial and Cartesian M7 tracing.",
    )
    (dest / "source.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("tower", "core", "tiles", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--strips", type=Path)
    cli.add_argument("--release", type=Path)
    cli.add_argument("--point", nargs=3, type=float)
    a = cli.parse_args()
    own = sources(a.tower, a.core, a.tiles)
    if a.point:
        ids, _, grid = using_marks(a.library, [a.point], own)
        export(a.out, grid, ids[0])
    elif a.strips and a.release:
        refs = panel(a.strips)
        marks = np.stack(
            [np.load(a.strips / (key + ".npy"))[24, 56] for key, p, n in refs]
        )
        other = chain.from_iterable(public_grids(a.release, tag) for tag in PANELS)
        rows = [{"strip": j, "n": len(p)} for j, (_, p, _) in enumerate(refs)]
        for name, grids in (("winding", other), ("combined", own)):
            ids, score, _ = using_marks(a.library, marks, grids, refs)
            print(name, len(ids), sum(ids >= 0), int(score.sum()), flush=True)
            for j, r in enumerate(rows):
                r[name + "_found"] = int(ids[j] >= 0)
                r[name] = int(score[j])
        table(a.out, rows)
    else:
        cli.error("Use --point X Y Z or supply both --strips and --release")
