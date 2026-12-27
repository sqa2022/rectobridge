"""Correct a trace with sparse observations, or expand a regular lattice of pins."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, find_objects

from front import bend, reconcile
from march import load
from relax import settle
from repair import read_mesh, write_mesh
from scan import Local, Tiles, Window
from tracer import mask


def suggest(known, area, count):
    """Farthest-first sites from the mask alone. No scan or reference required."""
    if not known.any() or not 0 <= count <= area.sum() or (known & area).any():
        raise ValueError("Invalid number of pins or overlapping masks")
    pins = np.zeros_like(known)
    for _ in range(count):
        d = distance_transform_edt(~(known | pins))
        pins.flat[(area * d).argmax()] = True
    return pins


def correct(source, mesh, known, area, sites, targets, weights, passes=2):
    """Interpolate the displacement field, then refine along local normals."""
    if (
        known.shape != mesh.shape[:2]
        or area.shape != known.shape
        or sites.shape != area.shape
    ):
        raise ValueError("Masks and mesh must have the same dimensions")
    if (
        (known & area).any()
        or (sites & ~area).any()
        or not sites.any()
        or not known.any()
    ):
        raise ValueError("Choose correction sites inside the target")
    if (
        targets.shape != (int(sites.sum()), 3)
        or not np.isfinite(targets).all()
        or (targets < 0).any()
        or (targets[:, 2] <= 0).any()
        or (targets >= source.end).any()
    ):
        raise ValueError("Supply one in-bounds xyz per correction")
    keep = known | sites
    if (mesh[known | area, 2] <= 0).any():
        raise ValueError("Start with a complete trace on the specified masks")
    out = mesh.copy()
    out[sites] = targets
    if np.array_equal(area, sites):
        return out
    box = find_objects((area | known).astype(np.uint8))[0]
    fixed = keep[box]
    movable = (area & ~sites)[box]
    delta = bend(out[box] - mesh[box], fixed)
    warped = mesh[box] + delta
    scan = Tiles(source, mesh[known].min(0))
    xyz = (warped - scan.origin).astype(np.float32)
    new = reconcile(scan, xyz, fixed, movable, weights, rounds=passes, screen=0.0005)
    out[area & ~sites] = new[movable] + scan.origin
    return out


def lattice(pins, stride):
    """A rectangular row/column grid. Stride is in units of two voxels."""
    if stride < 4 or stride % 4 or min(pins.shape[:2]) < 4:
        raise ValueError("Use at least 4 by 4 pins and a stride divisible by 4")
    if not np.isfinite(pins).all() or (pins[..., 2] <= 0).any():
        raise ValueError("Missing anchor on the lattice")
    y, x = (np.arange(n) * stride for n in pins.shape[:2])
    field = np.stack(
        [
            RectBivariateSpline(y, x, v)(np.arange(y[-1] + 1), np.arange(x[-1] + 1))
            for v in pins.transpose(2, 0, 1)
        ],
        axis=-1,
    ).astype(np.float32)
    fixed = np.zeros(field.shape[:2], bool)
    fixed[::stride, ::stride] = True
    field[::stride, ::stride] = pins
    return field, fixed


def drape(source, initial, fixed, weights, passes=2):
    scan = Window(source, initial.min((0, 1)) - 32, initial.max((0, 1)) + 32)
    result = settle(
        scan, scan.local(initial), weights, fixed, passes=passes, screen=0.03
    )
    out = scan.world(result)
    out[fixed] = initial[fixed]
    return out


def read_pins(path, area):
    sites = np.zeros_like(area)
    xyz = np.zeros((*area.shape, 3), np.float32)
    with path.open() as f:
        for r in csv.DictReader(f):
            y, x = int(r["row"]), int(r["col"])
            if (
                not 0 <= y < len(area)
                or not 0 <= x < area.shape[1]
                or not area[y, x]
                or sites[y, x]
            ):
                raise ValueError("Invalid or repeated pin")
            sites[y, x] = True
            xyz[y, x] = [float(r[c]) for c in "xyz"]
    return sites, xyz[sites]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", type=Path)
    p.add_argument("mesh", type=Path)
    p.add_argument("out", type=Path)
    actions = p.add_subparsers(dest="action", required=True)
    q = actions.add_parser("correct")
    for name in ("known", "area", "pins"):
        q.add_argument(name, type=Path)
    q = actions.add_parser("drape")
    q.add_argument("--stride", type=int, required=True)
    a = p.parse_args()
    scan = Local(a.volume)
    mesh, meta = read_mesh(a.mesh, native=False)
    w = load()
    if a.action == "correct":
        sx, sy = meta["scale"]
        if sx != sy or not 1 / 6 <= sx <= 0.5:
            raise ValueError("Use square grids with pitch 2 to 6")
        area = mask(a.area)
        sites, targets = read_pins(a.pins, area)
        result = correct(scan, mesh, mask(a.known), area, sites, targets, w)
    else:
        dense, fixed = lattice(mesh, a.stride)
        result = drape(scan, dense, fixed, w)
        sx = 0.5
    write_mesh(a.out, result, meta, scale=sx)


if __name__ == "__main__":
    main()
