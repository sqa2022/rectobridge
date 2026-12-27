"""Repair PHerc0139 seams. The target meshes enter only after fitting."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.ndimage import find_objects, label

from radial import area_cm2, credit
from radial_agreement import voluta
from radial_audit import Distances, write
from repair import write_mesh
from stitch import Chains, orientation, trace
from stitch_ct import SLICES, Raw, exposure
from stitch_data import BOUNDS, STEP, frame, gather
from stitch_fetch import verify

TARGET = {44: 44, 45: 45, 46: 45, 47: 47, 48: 48, 49: 49}
SCALE = STEP / 20.5
OFFSET = 2
NAMES = ("source", "same", "shift")


def fit(lib, p, n, profiles):
    chains = Chains(lib)
    same = trace(chains, profiles, False)
    moved = trace(chains, profiles)
    return [p, p + same[..., None] * n, p + moved[..., None] * n]


def distances(library, queries, turns, i, strict=False):
    with Distances(library, queries.reshape(-1, 3), limit=6) as ix:
        ix.update(voluta(turns, TARGET[i], strict), TARGET[i])
        return np.sqrt(ix.d2).reshape(queries.shape[:-1])


def reliable(grid, mask):
    """Yield connected subsets spanning at least two square millimetres."""
    labels, _ = label(mask)
    for j, box in enumerate(find_objects(labels), 1):
        m = labels[box] == j
        g = np.where(m[..., None], grid[box], -1)
        area = area_cm2(g)
        if area >= 0.02:
            yield g, area, box


def compare(i, meshes, n, turns, distance, raw, dest):
    # Keep only geometry in this comparison. Sample at +2 separately below.
    near = distances(distance, np.stack(meshes), turns, i)
    strict = distances(distance, meshes[2], turns, i, True)
    # Every retained vertex changed its agreement from >6 to <=3 voxels.
    ok = (near[0] > 6) & (strict <= 3)
    pieces = []
    for j, (g, area, box) in enumerate(reliable(meshes[2], ok)):
        tag = f"RB{i:03}-patch-{j:02}"
        write_mesh(dest / "patches" / tag, g, scale=SCALE)
        pieces.append(
            {
                "name": tag,
                "row": box[0].start,
                "col": box[1].start,
                "vertices": int((g[..., 2] > 0).sum()),
                "cm2": area,
            }
        )
    rows = []
    cuts = []
    for tag, q, e in zip(NAMES, meshes, near, strict=True):
        signed = orientation(q, n)
        if np.min(signed) <= 0:
            raise ValueError(f"Fold on {i} {tag}")
        rows.append(
            {
                "w": i,
                "method": tag,
                "target": TARGET[i],
                "n": int(e.size),
                "cm2": area_cm2(q),
                "within3": int((e <= 3).sum()),
                "within6": int((e <= 6).sum()),
                "min_projected_double_area": float(signed.min()),
            }
        )
        offsets = (0,) if tag == "source" else (0, OFFSET)
        for offset in offsets:
            sample = q + offset * n
            for k, z in enumerate(SLICES):
                total, live, w60, w70, w80 = exposure(raw, sample, z)
                if total <= 0 and sample[..., 2].min() < z < sample[..., 2].max():
                    raise ValueError(f"Missing intersection on {i} {tag} at {z}")
                if abs(total - live) > 0.0001:
                    raise ValueError(f"Missing CT on {i} {tag} at {z}")
                cuts.append(
                    {
                        "w": i,
                        "method": tag,
                        "offset": offset,
                        "z": z,
                        "split": "check" if k % 2 else "calibrate",
                        "length": total,
                        "weak60": w60,
                        "weak70": w70,
                        "weak80": w80,
                    }
                )
    write_mesh(dest / "segments" / f"RB{i:03}-sheet", meshes[2], scale=SCALE)
    return rows, cuts, pieces


def package(dest):
    info = credit()
    info["changes"] = (
        "Subdivided t2 meshes and traced M7 ridges across disputed seams. Patches screened on VOLUTA v1.1."
    )
    info["reference"] = (
        "https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac"
    )
    info["usage"] = (
        "Load one folder at a time. Patches are subsets of the six proposed surfaces. W045 and W046 overlap."
    )
    with ZipFile(dest / "stitch-vc3d.zip", "x", ZIP_DEFLATED) as archive:
        archive.writestr("source.json", json.dumps(info, indent=2))
        for top in ["segments", "patches"]:
            for path in sorted((dest / top).glob("*/*")):
                archive.write(path, path.relative_to(dest).as_posix())


def tables(dest, rows, cuts, pieces):
    for name, table in [("metrics", rows), ("cuts", cuts), ("pieces", pieces)]:
        write(dest / f"stitch-{name}.csv", table)
    package(dest)
    for tag in NAMES:
        data = [r for r in rows if r["method"] == tag and r["w"] != 45]
        n = sum(r["n"] for r in data)
        print(
            tag,
            n,
            *(round(sum(r[k] for r in data) / n, 5) for k in ("within3", "within6")),
        )
        for offset in (0, OFFSET):
            samples = [
                r
                for r in cuts
                if r["method"] == tag
                and r["offset"] == offset
                and r["w"] != 45
                and r["split"] == "check"
            ]
            if samples:
                total = sum(r["length"] for r in samples)
                print(
                    "offset",
                    offset,
                    *(
                        round(sum(r[k] for r in samples) / total, 5)
                        for k in ("weak60", "weak70", "weak80")
                    ),
                )


def study(m7, windings, turns, raw, lib, distance, dest):
    dest.mkdir(parents=True, exist_ok=False)
    rows, cuts, pieces = [], [], []
    for i in BOUNDS:
        p, n = frame(windings, i)
        meshes = fit(lib, p, n, gather(m7, p, n))
        a, b, c = compare(i, meshes, n, turns, distance, raw, dest)
        rows.extend(a)
        cuts.extend(b)
        pieces.extend(c)
        print(i, len(c), "patches", flush=True)
    tables(dest, rows, cuts, pieces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "stitch", "distance", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.root
    verify(root)
    study(
        root / "m7",
        root / "windings",
        root / "turns",
        Raw(root / "slices"),
        args.stitch,
        args.distance,
        args.out,
    )
