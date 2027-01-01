"""Transfer a winding across a tear using local tangents and a CT surface prediction."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as nd

from contact import Contact, pack
from repair import write_mesh
from rim import SCROLLS, Refinement
from scan_inputs import index
from winding_match import anchors, normals, register, secondary

SHAPES = {"PHerc1451": (7493, 2602, 2602), "PHerc0332": (4199, 1971, 1971)}


def bend(g):
    """Damp fine ripples and recover curvature at two and four grid steps."""
    n = normals(g)
    shift = np.zeros(g.shape[:2], "f")
    for step, weight in ((1, 0.4), (2, -0.16), (4, -0.03)):
        for axis in (0, 1):
            line = np.swapaxes(g, 0, axis)
            area = slice(step, -step)
            a, b = line[: -2 * step], line[2 * step :]
            h = np.sum((a + b - 2 * line[area]) * n.swapaxes(0, axis)[area], axis=-1)
            h[(a[..., 2] <= 0) | (b[..., 2] <= 0)] = 0
            # Saturate instead of suppressing the shortest-scale response
            # at a sharp spike. Otherwise the two coarser stencils amplify it.
            delta = (
                h / np.hypot(1, h / (22 * step))
                if step == 1
                else h / (1 + (h / (22 * step)) ** 2)
            )
            shift.swapaxes(0, axis)[area] += weight * delta
    return g + n * shift.clip(-7, 7)[..., None]


def labels(pairs):
    """A label must occur nearby. Two neighbouring turns never vote for a third."""
    turn = pairs["turn"]
    best = np.zeros_like(turn)
    strength = np.zeros(turn.shape, "f")
    for number in np.unique(turn[turn > 0]):
        y, x = np.where(turn == number)
        box = tuple(slice(max(0, v.min() - 7), v.max() + 8) for v in (y, x))
        mask = (turn[box] == number).astype("f")
        mass = nd.uniform_filter(mask, 15, mode="constant")
        take = (mass > strength[box]) & (mass > 1e-6)
        best[box][take] = number
        strength[box][take] = mass[take]
    return best


def corrected(grid, pairs, label):
    """Extend the local tangent displacement into the first unsupported row."""
    valid = (pairs["turn"] == label) & (label > 0)
    weight = nd.gaussian_filter(valid.astype("f"), 1)
    delta = nd.gaussian_filter(valid * pairs["offset"], 1) / (weight + 0.1)
    return grid + normals(grid) * delta[..., None]


def patches(grid, pairs, kernel, ct, *, vote=False):
    assigned = labels(pairs)
    if not vote:
        grid = corrected(grid, pairs, assigned)
    for number in np.unique(assigned[pairs["gap"]]):
        if not number:
            continue
        region = (assigned == number) & (grid[..., 2] > 0)
        # Leave one ring of overlap to measure normals at a boundary.
        mask = nd.maximum_filter(pairs["gap"] & region, 3) & region
        box = nd.find_objects(mask.astype("i1"))[0]
        g = grid[box].copy()
        if min(g.shape[:2]) < 2:
            continue
        g[~mask[box]] = -1
        fine = kernel.refine(g, 72, 0, sharpen=False)[0]
        if not nd.minimum_filter(fine[..., 2] > 0, 3, mode="constant").any():
            continue
        out = fine
        if not vote:
            # contact works in voxels half the pitch of the M7 grid.
            out = ct.fit(fine * 0.25) * 4
        flags = np.where(fine[..., 2] > 0, 3, 0).astype("u1")
        flags[np.any(out != fine, axis=2)] = 4
        yield int(number), out, flags, box


def emit(root, meta, kernel, source, archive, scan, links, ct, vote=False):
    root.mkdir()

    def save(name, grid, state, step):
        write_mesh(
            root / name,
            grid,
            meta,
            scale=1 / step,
            compression="deflate" if step == 36 else None,
        )
        tifffile.imwrite(
            root / name / "support.tif", state, compression="deflate", metadata=None
        )

    for number, name, g, step, inside in anchors(scan, source, kernel):
        if inside is None:
            save(name, g, (g[..., 2] > 0).astype("u1"), step)
            yield number, name, name, 0, 0
            continue
        for axis in (0, 1):
            a = np.moveaxis(inside, axis, 0)
            b = np.empty((2 * len(a) - 1, *a.shape[1:]), bool)
            b[::2], b[1::2] = a, a[1:] & a[:-1]
            inside = np.moveaxis(b, 0, axis)
        flags = np.where(g[..., 2] > 0, np.where(inside, 1, 2), 0).astype("u1")
        save(name, g if vote else bend(g), flags, step)
        yield number, name, name, 0, 0
    with np.load(links) as pairs:
        for key, g in secondary(scan, archive):
            data = pairs[key]
            if data.shape != g.shape[:2]:
                raise ValueError(f"Correspondence size differs for {key}")
            for number, chart, state, box in patches(g, data, kernel, ct, vote=vote):
                number -= 128
                name = f"{scan}_t{number:03}_{key}"
                save(name, chart, state, 36)
                yield number, name, key, box[0].start, box[1].start


def export(scan, primary, archive, root, kernel, links, ct, *, vote=False):
    volume, um, *_ = SCROLLS[scan]
    meta = {"volume_id": volume, "voxel_size": um}
    rows = list(emit(root, meta, kernel, primary, archive, scan, links, ct, vote))
    for file, n, header in [
        ("windings.csv", 2, ["turn", "folder"]),
        ("sources.csv", 5, ["turn", "folder", "source", "row", "column"]),
    ]:
        with (root / file).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(row[:n] for row in rows)


def benchmark(root, scorer, fibres):
    args = [str(fibres.resolve()), "umbilicus/PHerc1451.json", "9000", "12000"]
    for name in ("fused", "vote"):
        charts = root / name
        if charts.is_dir():
            args.append(f"{name}={charts.resolve()}@2.4")
    args.extend(["--only", "results/heldout_PHerc1451.json", "--unit", "8.64"])
    args.extend(["--out", str(root.resolve() / "scores.json")])
    subprocess.run(
        [sys.executable, "-m", "spiralrepair.score", *args], cwd=scorer, check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", choices=SHAPES)
    for key in ("primary", "archive", "masks", "rim_lib", "contact_lib", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--vote", action="store_true", help="Also export the vote without refitting"
    )
    p.add_argument(
        "--benchmark",
        nargs=2,
        type=Path,
        metavar=("SCORER", "V21"),
        help="Score PHerc1451 with a local checkout of spiral-fit-repair and the v21 fibre store",
    )
    args = p.parse_args()
    root, scan = args.out, args.scan
    if args.benchmark and scan != "PHerc1451":
        p.error("The v21 benchmark is for PHerc1451")
    root.mkdir(parents=True)
    key = scan[-4:] + "-1"
    manifest = args.masks / (key + ".json")
    index(key, manifest, False)
    pack(args.masks / key, manifest, root / "packed", SHAPES[scan])
    ct = Contact(root / "packed", args.contact_lib, SHAPES[scan])
    kernel = Refinement(args.rim_lib)
    links = root / "correspondence.npz"
    register(scan, args.primary, args.archive, kernel, links)
    for mode in ["fused", "vote"] if args.vote else ["fused"]:
        export(
            scan,
            args.primary,
            args.archive,
            root / mode,
            kernel,
            links,
            ct,
            vote=mode == "vote",
        )
    if args.benchmark:
        benchmark(root, *args.benchmark)


if __name__ == "__main__":
    main()
