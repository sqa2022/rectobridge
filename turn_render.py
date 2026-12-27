"""Render matched CT textures, a registered XY stack and whole-winding views."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from head_to_head import source
from prepare import Volume
from repair import read_mesh
from review import contrast
from trace_plates import read_ct
from turn_test import TURNS, reference
from winding import initialize

# Nearest supported centres to the largest request on each winding (first
# alphabetically on ties). Chosen before comparing the reconstructed meshes.
CENTRES = ((261, 286), (269, 362), (227, 418), (150, 208))
NAMES = ("cubic", "phase", "reference")


def meshes(root, work, name):
    where = work / name
    pins, _ = read_mesh(where / "pins.tifxyz", native=False)
    fit, _ = read_mesh(where / "fit.tifxyz", native=False)
    base, valid, fixed = initialize(pins, 8)
    g = reference(root, name)[: len(base), : base.shape[1]]
    return [base, fit, g], valid & (g[..., 2] > 0), fixed


def texture(volume, mesh, valid, step, scale=1):
    h, w = valid.shape
    y, x = np.indices(((h - 1) * step + 1, (w - 1) * step + 1), dtype="f4") / step
    keep = map_coordinates(valid.astype("f4"), (y, x), order=1) > 0.9999
    coords = y[keep], x[keep]
    world = np.stack(
        [map_coordinates(m, coords, order=1) for m in mesh.transpose(2, 0, 1)], axis=1
    )
    out = np.zeros(keep.shape, "f4")
    out[keep] = read_ct(volume, world / scale)
    return out, keep


def section(mesh, z, origin):
    """Intersect both triangles of every complete quad with one axial plane."""
    tl = mesh[:-1, :-1].reshape(-1, 3)
    tr = mesh[:-1, 1:].reshape(-1, 3)
    bl = mesh[1:, :-1].reshape(-1, 3)
    br = mesh[1:, 1:].reshape(-1, 3)
    pieces = []
    for u, v, w in ((tl, tr, br), (br, bl, tl)):
        tri = np.stack([u, v, w], axis=1)
        above = tri[:, :, 2] > z
        cut = (above != np.roll(above, 1, axis=1)) & (tri[:, :, 2] > 0).all(1)[:, None]
        a, b = tri[cut], np.roll(tri, 1, axis=1)[cut]
        t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        pieces.append(
            (a[:, :2] + t[:, None] * (b - a)[:, :2] - origin).reshape(-1, 2, 2)
        )
    return np.round(np.concatenate(pieces), 2)


def local(v, fields, good, centre, dest):
    y, x = centre
    box = np.s_[y - 24 : y + 25, x - 24 : x + 25]
    if not good[box].all():
        raise ValueError("Comparison cut intersects a missing reference cell")
    pieces = [g[box] for g in fields]
    # The contrast window is shared by the three surfaces.
    values = np.stack([texture(v, g, good[box], 20)[0] for g in pieces])
    high = values - gaussian_filter(values, (0, 12, 12))
    correlations = [np.corrcoef(im.ravel(), high[2].ravel())[0, 1] for im in high[:2]]
    # Axial CT slab registered in native xyz coordinates.
    pos = np.rint(fields[2][y, x]).astype(int)
    half = np.array([110, 80, 20])
    lo = pos - half
    with ThreadPoolExecutor(4) as pool:
        slab = v.crop(lo, pos + half + 1, pool)
    cuts = contrast(slab[::2])
    lines = {}
    for i in range(len(cuts)):
        for name, mesh in zip(NAMES, pieces, strict=True):
            lines[f"{name}{i}"] = section(mesh, int(lo[2] + i * 2), lo[:2])
    np.savez_compressed(
        dest / "detail.npz",
        textures=contrast(values),
        cuts=cuts,
        lo=lo,
        correlations=correlations,
        **lines,
    )
    print(dest.name, "texture correlations", np.round(correlations, 3), flush=True)


def whole(v, fields, ok, dest):
    samples = [texture(v, g, ok, 5, 4) for g in fields]
    mask = samples[0][1]
    views = np.stack([im[mask] for im, _ in samples])
    for label, pixels in zip(NAMES, contrast(views), strict=True):
        out = np.full(mask.shape, 255, dtype="u1")
        out[mask] = pixels
        Image.fromarray(out).save(dest / (label + ".webp"), quality=87, method=4)
    print(dest.name, "overview", out.shape, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("render", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument("--quarter", type=Path, default=Path("quarter"))
    p.add_argument("--mode", choices=["detail", "whole", "both"], default="both")
    p.add_argument("--turn", choices=TURNS)
    args = p.parse_args()
    native = source("PHerc0139", args.cache)
    if args.mode != "detail":
        scaled = Volume(native.url[:-1] + "2", "PHerc0139", args.quarter)
    for name, centre in zip(TURNS, CENTRES, strict=True):
        if args.turn and args.turn != name:
            continue
        fields, common, _ = meshes(args.refs, args.work, name)
        dest = args.render / name
        dest.mkdir(parents=True, exist_ok=True)
        if args.mode != "whole":
            local(native, fields, common, centre, dest)
        if args.mode != "detail":
            whole(scaled, fields, common, dest)


if __name__ == "__main__":
    main()
