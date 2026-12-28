"""Co-locate the independent strip, t2, original and refined turns on native CT."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from crossing_ct import DEPTH, HALF, SITES
from leaf_book import grey, jpeg
from mates import table
from outer_planes import anchored, matched
from outer_planes import lines as segments
from radial import Patch, sheets
from repair import write_mesh
from stitch_ct import Raw, sample_lines
from turn_render import section
from turn_test import reference

CUTOFF = 72


def cut(mesh, origin):
    """Bound the work for all 13 adjacent sections, including a halo of two cells."""
    where = np.where(
        (abs(mesh[..., 2] - origin[2]) < 64)
        & (abs(mesh[..., 0] - origin[0]) < HALF + 64)
        & (abs(mesh[..., 1] - origin[1]) < HALF + 64)
    )
    if not where[0].size:
        return np.full((2, 2, 3), -1, dtype="f")
    return mesh[tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in where)]


def independent(grid, p, xyz, turn):
    # One fixed relation between the ordinal in the long strip and the turn number.
    # No search for the most favourable surface in each microscopic window.
    col = (turn - 10) * grid.angles - p.column
    row = round((xyz[2] - grid.first_z) / grid.dz) - p.row
    lo = max(row - 4, 0)
    left = max(col, 0)
    radius = p.radius[lo : row + 5, left : col + grid.angles]
    return cut(Patch(p.row + lo, p.column + left, radius).xyz(grid), xyz)


def measure(image, lines):
    if not len(lines):
        return np.zeros(4)
    q, weight = sample_lines(lines)
    radius = np.linalg.norm(q - HALF, axis=1)
    value = map_coordinates(image, q.T[::-1], order=1)
    take = (radius <= CUTOFF) & np.isfinite(value)
    return np.array(
        [weight[take].sum(), *[weight[take & (value < t)].sum() for t in (60, 70, 80)]]
    )


def cases(root, adjusted, windings, archive, raw, export=None):
    g, _, p = next(sheets(archive, allow_strips=True))
    if (p.column, p.row, g.dz, g.angles) != (23995, 8, 12, 768):
        raise ValueError("Use the pinned first long strip")
    for i, site in enumerate(SITES):
        coord = np.array(site)
        origin = coord[:2] - HALF
        layer = 44 if i < 3 else 46
        surfaces = {}
        for turn in (layer, layer + 1):
            name = f"PHerc0139_t{turn:03}"
            surfaces[f"S{turn - 10}"] = independent(g, p, coord, turn)
            surfaces[f"T{turn}"] = cut(reference(root, name), coord)
            surfaces[f"R{turn}"] = cut(reference(adjusted, name), coord)
        for winding in [45, 46] if i < 3 else [47]:
            surfaces[f"W{winding}"] = cut(
                reference(windings, f"0139_w0{winding}"), coord
            )
        frames = []

        def read(z, lo=origin, hi=coord[:2] + HALF + 1):
            return raw.plane(z, lo, hi)

        anchors = list(
            anchored(
                surfaces, site, DEPTH, read(site[2] - DEPTH), read(site[2] + DEPTH)
            )
        )
        if export:
            levels = np.arange(site[2] - DEPTH, site[2] + DEPTH + 1)[:, None]
            for _, key, _, shifted in anchors:
                xyz = np.empty((*shifted.shape[:2], 3), "f")
                xyz[..., :2] = shifted + origin
                xyz[..., 2] = levels
                xyz[~np.isfinite(xyz).all(-1)] = -1
                if (xyz[..., 2] > 0).any():
                    write_mesh(
                        export / f"case-{i + 1}-{key}.tifxyz",
                        xyz,
                        {"volume_id": "20250728140407", "voxel_size": 9.362},
                        scale=1,
                    )
        paired = {key: np.zeros(7, int) for _, key, _, _ in anchors}
        stats = {name: np.zeros(4) for name in surfaces}
        for z in range(coord[2] - DEPTH, coord[2] + DEPTH + 1):
            plane = read(z)
            if not np.isfinite(plane).all():
                raise ValueError(f"Missing CT near {site}")
            paths = {}
            for key, surface in surfaces.items():
                lines = section(surface, z, origin)
                lines = lines[
                    (lines.min(1) < 2 * HALF).all(1) & (lines.max(1) >= 0).all(1)
                ]
                stats[key] += measure(plane, lines)
                paths[key] = lines.tolist()
            j = len(frames)
            for _, key, base, shifted in anchors:
                paths[key] = np.round(segments(shifted[j]), 2).tolist()
                if 0 < j < 2 * DEPTH:
                    paired[key] += matched(plane, base[j], shifted[j], CUTOFF)
            frames.append(
                {"z": int(z), "image": jpeg(grey(plane, ink=False), 96), "paths": paths}
            )
        scores = [
            {
                "site": i + 1,
                "trace": k,
                "length": s[0],
                "low60": s[1],
                "low70": s[2],
                "low80": s[3],
            }
            for k, s in stats.items()
        ]
        pairs = [
            dict(
                site=i + 1,
                trace=k,
                samples=int(s[0]),
                **{
                    f"{tag}{cut}": int(s[1 + j * 2 + q])
                    for j, cut in enumerate((60, 70, 80))
                    for q, tag in enumerate(("before", "after"))
                },
            )
            for k, s in paired.items()
        ]
        yield {
            "xyz": site,
            "r": CUTOFF,
            "frames": frames,
            "scores": scores,
            "paired": pairs,
        }


def run(root, adjusted, windings, archive, ct, out):
    out.mkdir(parents=True, exist_ok=True)
    data = list(cases(root, adjusted, windings, archive, ct, out / "windows"))
    table(out / "sites.csv", [s for p in data for s in p["scores"]])
    table(out / "paired.csv", [s for p in data for s in p["paired"]])
    (out / "sites.js").write_text(
        "window.sites="
        + json.dumps(data, allow_nan=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("turns", "adjusted", "windings", "strip", "slices", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cache", type=Path)
    a = parser.parse_args()
    ct = Raw(a.slices, a.cache)
    if a.prior:
        ct.files.update(Raw(a.prior).files)
    run(a.turns, a.adjusted, a.windings, a.strip, ct, a.out)
