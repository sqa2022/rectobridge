"""Trace a papyrus surface from one seed, a free edge or a pair of masks."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, find_objects

from front import bend, reconcile, spread
from march import grow, load
from point import unfold
from relax import settle
from repair import read_mesh, write_mesh
from scan import Local, Tiles, Window


def seed_patch(source, seed, radius, weights):
    seed = np.asarray(seed, np.float32)
    if seed.shape != (3,) or not np.isfinite(seed).all():
        raise ValueError("Seed must be an xyz point")
    padding = radius * 4 + 25
    scan = Window(source, seed - padding, seed + padding)
    initial = unfold(scan, scan.local(seed), radius, weights)
    fixed = np.zeros(initial.shape[:2], bool)
    fixed[radius, radius] = True
    out = settle(scan, initial, weights, fixed, passes=2, screen=0.03)
    return scan.world(out)


def extend(source, grid, steps, weights):
    seed = grid[:, -8:]
    if (seed[..., 2] <= 0).any():
        raise ValueError("Choose a complete right edge with no missing vertices")
    padding = steps * 2 + 32
    scan = Window(source, seed.min((0, 1)) - padding, seed.max((0, 1)) + padding)
    more = grow(scan, scan.local(seed), steps, weights)
    return np.concatenate((grid, scan.world(more)), axis=1)


def patch(source, grid, known, area, pitch, weights):
    """Retain only approved input vertices and newly inferred area vertices."""
    if known.shape != grid.shape[:2] or area.shape != known.shape:
        raise ValueError("Masks must have one pixel per mesh vertex")
    if (
        known.dtype != bool
        or area.dtype != bool
        or not area.any()
        or not known.any()
        or (known & area).any()
    ):
        raise ValueError("Supply disjoint, nonempty boolean masks")
    if not 2 <= pitch <= 6:
        raise ValueError("Use a grid pitch between two and six voxels")
    if not np.isfinite(grid[known]).all() or (grid[known, 2] <= 0).any():
        raise ValueError("The known mask includes a missing coordinate")
    region = find_objects((known | area).astype(np.uint8))[0]
    k, a = known[region], area[region]
    if min(k.shape) < 3:
        raise ValueError("Provide at least three rows and columns")
    xyz = np.where(k[..., None], grid[region], 0).astype(np.float32)
    scan = Tiles(source, xyz[k].min(0))
    xyz[k] = (xyz[k] - scan.origin).astype(np.float32)
    grown = spread(scan, xyz, k, a, pitch, weights, width=1.8, snap=0.6)
    # A closed rim constrains the long wavelengths. Outside a rim the same
    # extrapolator can pull a growing edge across several windings.
    closed = binary_fill_holes(k)[a].all()
    if closed:
        grown[a] = (grown[a] + bend(xyz, k)[a]) * 0.5
    updated = reconcile(
        scan, grown, k, a, weights, rounds=1, screen=0.0002 if closed else 0.02
    )
    out = np.full(grid.shape, -1, np.float32)
    out[known] = grid[known]
    out[area] = updated[a] + scan.origin
    if (
        not np.isfinite(out[area]).all()
        or (out[area] < 0).any()
        or (out[area] >= source.end).any()
    ):
        raise ValueError("Trace left the available scan")
    return out


def mask(path):
    with Image.open(path) as im:
        return np.array(im.convert("L")) > 0


def masked(source, sheet, known, area, output, weights):
    grid, meta = read_mesh(sheet, native=False)
    sx, sy = meta["scale"]
    if sx <= 0 or sx != sy:
        raise ValueError("Expected equal positive TIFXYZ scale factors")
    traced = patch(source, grid, mask(known), mask(area), 1 / sx, weights)
    write_mesh(output, traced, meta, scale=sx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("point", "edge", "patch"):
        p = actions.add_parser(name)
        p.add_argument("scan", type=Path)
        if name == "point":
            p.add_argument(
                "--seed", nargs=3, type=float, required=True, metavar=("X", "Y", "Z")
            )
            p.add_argument(
                "--radius", type=int, default=20, help="Grid steps, a multiple of four"
            )
        else:
            p.add_argument("sheet", type=Path)
        if name == "edge":
            p.add_argument("--steps", type=int, default=64)
        if name == "patch":
            p.add_argument("--known", type=Path, required=True)
            p.add_argument("--area", type=Path, required=True)
        p.add_argument("out", type=Path)
    args = parser.parse_args()
    source = Local(args.scan)
    w = load()
    if args.action == "point":
        write_mesh(args.out, seed_patch(source, args.seed, args.radius, w))
    elif args.action == "edge":
        grid, meta = read_mesh(args.sheet)
        write_mesh(args.out, extend(source, grid, args.steps, w), meta)
    else:
        masked(source, args.sheet, args.known, args.area, args.out, w)


if __name__ == "__main__":
    main()
