"""Audit chart addresses, direct mask samples, strip spacing and narrow necks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, label

from helix import ARCHIVE
from helix_cross import locate
from mates import table
from radial import Patch, sheets
from radial_scan import GRID
from repair import read_mesh
from roll_check import lookup


def audit_sources(p, source, charts):
    """Decode every chart address separately from the flow solution."""
    w = GRID.angles
    if (
        p.radius.shape != source.shape
        or source.max() > len(charts)
        or (source[p.radius == 0] != 0).any()
    ):
        raise ValueError("Bad source labels")
    last = np.zeros((len(p.radius), w), np.int32)
    minimum = np.inf
    added = []
    for x in range(0, source.shape[1], w):
        s = source[:, x : x + w]
        r = p.radius[:, x : x + w]
        y, j = np.nonzero(r)
        angles = (j + p.column + x) % w
        old = last[y, angles]
        gap = r[y, j] - old
        if (old > 0).any():
            minimum = min(minimum, int(gap[old > 0].min()))
        last[y, angles] = r[y, j]
        ids = s[y, j]
        added.append(locate(p, y[ids == 0], x + j[ids == 0]))
        for k in np.unique(ids[ids > 0]):
            original = charts[k - 1]
            keep = ids == k
            v = y[keep] + p.row - original.row
            u = angles[keep] - original.column
            if (
                v.min() < 0
                or u.min() < 0
                or v.max() >= len(original.radius)
                or u.max() >= original.radius.shape[1]
                or not np.array_equal(original.radius[v, u], r[y[keep], j[keep]])
            ):
                raise ValueError("Chart address mismatch")
    if minimum < 40:
        raise ValueError("Violation of the five-voxel separation")
    return np.concatenate(added), minimum / 8 if np.isfinite(minimum) else ""


def weights(p):
    areas = np.empty((len(p.radius) - 1, p.radius.shape[1] - 1), np.float32)
    for start in range(0, len(areas), 32):
        v = Patch(p.row + start, p.column, p.radius[start : start + 33]).xyz(GRID)
        a = v[:-1, :-1]
        d = v[1:, 1:] - a
        areas[start : start + len(a)] = (
            sum(
                np.linalg.norm(np.cross(d, b - a), axis=2)
                for b in (v[1:, :-1], v[:-1, 1:])
            )
            * 0.5
        )
    return areas


def necks(p):
    """Erode complete faces with a cross, measuring the largest component."""
    ok = p.radius > 0
    live = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    area = weights(p)
    for n in range(4):
        ids, count = label(live)
        if n == 0 and count != 1:
            raise ValueError("Expected one connected surface")
        cm2 = np.bincount(ids.ravel(), area.ravel())[1:] * (GRID.voxel_um / 10000) ** 2
        span = 0
        if count:
            cols = np.flatnonzero((ids == cm2.argmax() + 1).any(0))
            span = int(cols[-1] - cols[0] + 2)
        yield {
            "erosions": n,
            "components": count,
            "cm2": float(cm2.sum()),
            "largest_cm2": float(cm2.max(initial=0)),
            "largest_turns": span / GRID.angles,
        }
        live = binary_erosion(live)


def check_mesh(p, folder):
    raw, meta = read_mesh(folder, native=False)
    if raw.shape[:2] != p.radius.shape or meta["scale"] != [1 / GRID.dz] * 2:
        raise ValueError("Changed output sampling")
    for start in range(0, len(raw), 32):
        xyz = Patch(p.row + start, p.column, p.radius[start : start + 32]).xyz(GRID)
        if not np.array_equal(raw[start : start + 32], xyz):
            raise ValueError("Exported XYZ mismatch")


def check(folder, cache):
    inputs = [p for _, _, p in sheets(ARCHIVE)]
    extra = []
    audit = []
    widths = []
    with np.load(folder / "source.npz") as db:
        for i, (g, record, p) in enumerate(
            sheets(folder / "strips.zip", allow_strips=True)
        ):
            if g != GRID:
                raise ValueError("Unexpected survey")
            owner = db[str(i)]
            xyz, gap = audit_sources(p, owner, inputs)
            extra.append(xyz)
            mesh = folder / f"helix-{i:02}.tifxyz"
            if mesh.exists():
                check_mesh(p, mesh)
            widths.extend({"strip": i, **line} for line in necks(p))
            if not np.isclose(widths[-4]["cm2"], record["cm2"], rtol=1e-6):
                raise ValueError("Area mismatch")
            audit.append(
                {
                    "strip": i,
                    "original": int(np.count_nonzero(owner)),
                    "added": len(xyz),
                    "spacing_min": gap,
                    "exported": int(mesh.exists()),
                }
            )
    centers = np.concatenate(extra).astype(np.float32)
    if len(centers) and not (lookup(cache, centers) == 1).all():
        raise ValueError("Unconfirmed mask sample")
    return audit, widths


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    audit, widths = check(args.folder, args.cache)
    table(args.folder / "sources.csv", audit)
    table(args.folder / "widths.csv", widths)
    print(
        len(audit),
        sum(row["original"] for row in audit),
        sum(row["added"] for row in audit),
    )
