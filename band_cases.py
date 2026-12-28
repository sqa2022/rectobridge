"""Check the same 51 intact strips against the original and extended PHerc0800 tiles."""

import argparse
from pathlib import Path

import numpy as np

from band_score import panel, public_grids
from cross_band import charts
from directions import BAND
from mates import table
from ray_check import Rays
from tower_score import surfaces


def check(refs, methods):
    rows = [{"strip": i, "n": len(p)} for i, (_, p, n) in enumerate(refs)]
    for name, grids in methods.items():
        rays = Rays(refs, cosine=np.cos(np.deg2rad(15)))
        for xyz in grids:
            rays.measure(xyz)
        for i, r in enumerate(rays.results()):
            rows[i][name] = r["at3"]
            rows[i][name + "_one"] = r["single3"]
        print(name, int((rays.best <= 3).sum()), rays.single.sum(), flush=True)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("strips", "release", "radial", "tiles", "extended", "out"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    methods = {
        "winding": public_grids(a.release, BAND),
        "radial": surfaces(a.radial),
        "tiles": charts(a.tiles, "PHerc0800"),
        "extended": charts(a.extended, "PHerc0800"),
    }
    table(a.out, check(panel(a.strips, BAND), methods))
