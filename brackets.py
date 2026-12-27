"""Sample a bracket, build the study inputs or fit a set of intervening layers."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from infill import WEIGHTS, inputs, load, predict
from infill_study import OPEN, cases, file
from layers import download
from repair import read_mesh, write_mesh
from ripple import Surface
from turn_test import cm2
from winding import SCALE


def coordinates(path):
    mesh, meta = read_mesh(path, native=False)
    if not np.allclose(meta["scale"], SCALE, rtol=0.001):
        raise ValueError("Expected a PHerc0139 t2 grid at native registration scale")
    grid = mesh.astype("f8")
    grid[mesh[..., 2] <= 0] = np.nan
    return grid


def profile(m, rays):
    """Read the m7 line including four voxels of context outside each endpoint."""
    d = np.arange(-4, int(rays.width.max()) + 6, dtype="f4")
    z = np.zeros((len(rays.width), len(d)), "u1")
    x, y, h = (rays.origin // 96).T
    order = np.argsort(h * 1e4 + x * 100 + y)
    for j in range(0, len(order), 6144):
        take = order[j : j + 6144]
        i, t = np.nonzero(d[None, :] <= rays.width[take, None] + 4)
        ix = take[i]
        xyz = rays.origin[ix] + rays.direction[ix] * d[t, None]
        z[ix, t] = m.at(xyz) > 0
    return np.packbits(z, axis=1)


def sample(volume, lower, upper):
    import between

    rays = between.bracket(coordinates(lower), coordinates(upper))
    return rays, profile(volume, rays)


def store(path, rays, data, *, include_geometry=False, truth=None):
    content = {"data": data, "width": rays.width, "mask": rays.mask}
    if include_geometry:
        content.update(origin=rays.origin, direction=rays.direction)
    if truth is not None:
        content["truth"] = truth
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **content)


def prepare(volume, work, refs):
    for _, (a, b) in cases():
        out = file(work, a, b)
        if out.exists():
            continue
        rays, data = sample(volume, download(refs, a), download(refs, b))
        truth = np.empty((len(rays.width), b - a - 1))
        for j, i in enumerate(range(a + 1, b)):
            depth = rays.intersect(coordinates(download(refs, i)))
            depth[~((depth > 0) & (depth < rays.width))] = np.nan
            truth[:, j] = depth
        store(out, rays, data, include_geometry=(a, b) == OPEN, truth=truth)
        print(out, flush=True)


def contiguous(valid, minimum=64):
    """Keep connected patches of complete quads, removing isolated vertices."""
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]
    ids, n = label(cells)
    sizes = np.bincount(ids.ravel(), minlength=n + 1)
    sizes[0] = 0
    chosen = sizes[ids] >= minimum
    keep = np.zeros_like(valid)
    for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)):
        keep[y : y + chosen.shape[0], x : x + chosen.shape[1]] |= chosen
    return keep


def surfaces(origin, direction, mask, z, quality, threshold):
    for layer, conf in zip(z.T, quality.T, strict=True):
        valid = mask.copy()
        valid[mask] = conf >= threshold
        keep = contiguous(valid) if threshold > 0 else valid
        mesh = np.full((*mask.shape, 3), -1, "f4")
        mesh[mask] = origin + direction * layer[:, None]
        mesh[~keep] = -1
        yield mesh, keep


def fit(path, out, weights, k, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("The review threshold must be between zero and one")
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    torch.set_num_threads(2)
    with np.load(path) as probes:
        mask = probes["mask"]
        w = probes["width"]
        x = inputs(mask, w, np.unpackbits(probes["data"], axis=1))
        votes, z, quality = predict(load(weights), x, w, k)
        print("Count scores for 0 to 3 sheets", votes.round(4))
        if k is None and votes.max() < 0.6:
            print("Ambiguous count. Inspect the bracket and choose --layers.")
            return
        if z.shape[1] == 0:
            print("No intervening layer predicted.")
            return
        grids = surfaces(
            probes["origin"], probes["direction"], mask, z, quality, threshold
        )
    for j, (mesh, keep) in enumerate(grids, 1):
        if not keep.any():
            print("No patch passed the screen for layer", j)
            continue
        target = out / f"{out.name}-layer{j}.tifxyz"
        write_mesh(target, mesh, scale=SCALE)
        print(target, keep.sum(), "vertices", round(cm2(mesh, keep), 3), "cm^2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    one = cmd.add_parser(
        "sample", help="Prepare an offline input from two meshes on PHerc0139"
    )
    one.add_argument("lower", type=Path)
    one.add_argument("upper", type=Path)
    one.add_argument("output", type=Path)
    batch = cmd.add_parser("study", help="Prepare all evaluation and training pairs")
    batch.add_argument("work", type=Path)
    batch.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    for sub in (one, batch):
        sub.add_argument("--cache", type=Path, default=Path("m7"))
    insert = cmd.add_parser(
        "fit", help="Infer from a saved bracket without a network connection"
    )
    insert.add_argument("input", type=Path)
    insert.add_argument("out", type=Path)
    insert.add_argument("--weights", type=Path, default=WEIGHTS[23])
    insert.add_argument("--layers", type=int, choices=(1, 2, 3))
    insert.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Set to zero to keep every sampled point",
    )
    args = p.parse_args()
    if args.action == "fit":
        fit(args.input, args.out, args.weights, args.layers, args.threshold)
    elif args.action == "sample":
        rays, data = sample(Surface(args.cache), args.lower, args.upper)
        store(args.output, rays, data, include_geometry=True)
    else:
        prepare(Surface(args.cache), args.work, args.refs)


if __name__ == "__main__":
    main()
