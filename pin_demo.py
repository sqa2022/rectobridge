"""Fit a 193 x 193 surface from the 49 xyz positions bundled for one real CT crop."""

import argparse
import csv
from pathlib import Path

import numpy as np

from anchors import correct, drape, lattice, read_pins
from field import HERE, SCAN
from march import load
from pin_review import make
from prepare import Volume
from repair import write_mesh


def inputs():
    points = {}
    with (HERE / "results" / "pins.csv").open() as f:
        for r in csv.DictReader(f):
            grid = points.setdefault(r["id"], np.full((7, 7, 3), np.nan, "f4"))
            grid[int(r["row"]), int(r["col"])] = [float(r[k]) for k in "xyz"]
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--id", dest="key", default="PHerc0800-x03634-y05888-z09522")
    p.add_argument(
        "--pins", type=Path, help="Optional correction CSV from the matching CT fit"
    )
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    grids = inputs()
    if args.key not in grids:
        p.error("Choose an ID from results/pins.csv")
    weights = load()
    source = Volume(SCAN, "PHerc0800", args.cache)
    initial, fixed = lattice(grids[args.key], 32)
    fitted = drape(source, initial, fixed, weights)
    write_mesh(args.out / "trace.tifxyz", fitted)
    if args.pins:
        pins, targets = read_pins(args.pins, ~fixed)
        improved = correct(source, fitted, fixed, ~fixed, pins, targets, weights)
        write_mesh(args.out / "corrected.tifxyz", improved)
        np.testing.assert_array_equal(improved[pins], targets)
        np.testing.assert_array_equal(improved[fixed], initial[fixed])
    make(
        source,
        args.key,
        {"spline": initial, "drape": fitted},
        32,
        args.out / "review.html",
    )


if __name__ == "__main__":
    main()
