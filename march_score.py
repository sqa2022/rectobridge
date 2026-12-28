"""Test automatically launched local charts against fixed ATLAS rays."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc
from scipy.spatial import cKDTree

from march_local import March, batches, configuration, launches, stacks, supported
from mates import table
from prepare import index
from ray_check import LINKS, Rays
from slab_score import references
from survey import ROOT, checksums, volume


def distances(kernel, grids, p, u):
    """Exact line intersections for a batch with a common in-plane origin."""
    f = kernel.lib.intersections
    ptr, num = ct.c_void_p, ct.c_int
    f.argtypes = [ptr, num, num, ptr, ptr, num, ptr]
    f.restype = num
    p, u = [np.ascontiguousarray(x, dtype="f8") for x in (p, u)]
    grids = np.ascontiguousarray(grids, dtype="f4")
    if (
        grids.ndim != 3
        or grids.shape[1] != grids.shape[2]
        or p.ndim != 2
        or p.shape[1] != 3
        or u.shape != p.shape
        or len(grids) * len(p) > 100000000
    ):
        raise ValueError("Expected square charts and matching ray arrays")
    out = np.empty((len(grids), len(p)))
    if not f(
        grids.ctypes.data,
        grids.shape[1],
        len(grids),
        p.ctypes.data,
        u.ctypes.data,
        len(p),
        out.ctypes.data,
    ):
        raise ValueError("Invalid intersection batch")
    return out


def measure(kernel, grids, indices, positions, unit, ray):
    # Keep the best count on one mesh separately from the union of meshes.
    d = distances(kernel, grids, positions, unit)
    ray.best[indices] = np.minimum(ray.best[indices], d.min(0))
    r, j = np.nonzero(d <= 3)
    if len(r):
        stride = len(ray.single)
        count = np.bincount(
            r * stride + indices[j] // ray.stride, minlength=len(grids) * stride
        )
        ray.single = np.maximum(ray.single, count.reshape(-1, stride).max(0))


def evaluate(
    kernel, mask, refs, offsets=(8,), stride=10, radius=25, *, inner_center=None
):
    ray = Rays(refs)
    stats = []
    for axis in (0, 1):
        v = np.ascontiguousarray(mask.swapaxes(1, 2) if axis else mask)
        pos, unit = [
            np.ascontiguousarray(a[:, [2, 1 - axis, axis]]) for a in (ray.p, ray.n)
        ]
        tree = cKDTree(pos[:, :2])
        for offset in offsets:
            sites = launches(v, stride, offset)
            totals = np.zeros(5, dtype=np.int64)
            seen = accepted = adjusted = 0
            # Only skip an entire column of launches if its projected square
            # cannot meet any six-voxel normal, regardless of the seed depth.
            for stack in stacks(sites):
                center = stack[0, :2] * 4
                ids = np.array(
                    tree.query_ball_point(center, 8 * radius + 6.001, p=np.inf), int
                )
                if not len(ids):
                    continue
                probe = pos[ids].copy()
                probe[:, :2] -= center - 8 * radius
                for seeds, raw, counts in batches(kernel, v, stack, radius):
                    seen += len(seeds)
                    ok = supported(counts)
                    if not ok.any():
                        continue
                    totals += counts[ok].sum(0)
                    accepted += int(ok.sum())
                    charts = raw[ok]
                    if inner_center is not None:
                        charts, changed = kernel.skin(
                            v, seeds[ok], charts, inner_center[axis]
                        )
                        adjusted += int(changed.sum())
                    measure(kernel, charts, ids, probe, unit[ids], ray)
            record = dict(
                axis=axis,
                offset=offset,
                launches=len(sites),
                evaluated=seen,
                accepted=accepted,
                **dict(
                    zip(
                        ("faces", "probes", "center", "inner", "outer"),
                        totals.tolist(),
                        strict=True,
                    )
                ),
            )
            if inner_center is not None:
                record["broad"] = adjusted
            print(record, flush=True)
            stats.append(record)
    return list(ray.results()), stats


def run(kernel, folder, cache, reg, out, alternate=False, *, inner_center=None):
    refs = list(references(folder, index(folder), reg))
    mask = volume(reg, cache, checksums(ROOT / "survey-blocks.csv"))
    mask, shift_voxels, first = configuration(mask, alternate)
    refs = [(uid, p - shift_voxels, unit) for uid, p, unit in refs]
    if inner_center is not None:
        inner_center = (
            np.asarray(inner_center)
            - np.array(reg["zyx"])[::-1][:2] * 768
            - shift_voxels
        )
    rows, stats = evaluate(
        kernel, mask, refs, offsets=(first,), inner_center=inner_center
    )
    key = reg["scroll"]
    table(out / (key + ".csv"), rows)
    table(out / (key + "-stats.csv"), stats)
    print(
        key,
        {k: sum(x[k] for x in rows) for k in ("n", "at2", "at3", "at6", "single3")},
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("strips", "cache", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--alternate", action="store_true")
    cli.add_argument("--inner-center", nargs=2, type=float, metavar=("X", "Y"))
    cli.add_argument("--scroll", nargs="+", choices=sorted(LINKS), default=list(LINKS))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    regions = {
        r["scroll"]: r for r in json.loads((ROOT / "survey-boxes.json").read_bytes())
    }
    blosc.set_nthreads(1)
    kernel = March(args.library)
    for key in args.scroll:
        run(
            kernel,
            args.strips,
            args.cache,
            regions[key],
            args.out,
            args.alternate,
            inner_center=args.inner_center,
        )
