"""Measure the crossings at the saved height cuts on unused half-steps."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from height import GRID, MANIFEST, STEP, brick, manifest
from height_join import STRIDE
from mates import table
from radial import sheets
from radial_scan import MANIFEST as ORIGINAL
from radial_scan import blocks
from roll_check import nearest


def crossings(p):
    """One sample at the center of each complete face crossing a height cut."""
    for edge in range((p.row // STRIDE + 1) * STRIDE, p.row + len(p.radius), STRIDE):
        line = edge - p.row
        r = p.radius[line - 1 : line + 1].astype(float) / 8
        ok = (r > 0).all(0)
        j = np.flatnonzero(ok[:-1] & ok[1:])
        if not len(j):
            continue
        a = (p.column + j + 0.5) * 2 * np.pi / GRID.angles
        unit = np.column_stack((np.sin(a), np.cos(a), np.zeros_like(a)))
        radius = (r[:, j] + r[:, j + 1]) * 0.5
        left, right = [
            v[:, None] * unit + [GRID.cx, GRID.cy, z * GRID.dz]
            for v, z in zip(radius, (edge - 1, edge), strict=True)
        ]
        yield edge, left, right, unit


def probes(xyz, unit, cache, inputs, scale):
    """Nearest stored voxels at the estimated radius and two displaced radii."""
    query = np.concatenate([xyz + k * unit for k in (0, -12, 12)])
    pos = np.rint(query[:, ::-1] / scale).astype(int)
    ids, local = divmod(pos, STEP)
    result = np.full(len(query), -1, "i1")
    order = np.lexsort(ids.T[::-1])
    for key, seq in groupby(order, key=lambda j: tuple(ids[j])):
        if key in inputs:
            idx = np.fromiter(seq, int)
            v = brick(cache, key, inputs[key], False)
            result[idx] = v[tuple(local[idx].T)] > 0
    return result.reshape(3, -1)


def summarize(values):
    ok = (values >= 0).all(0)
    a, b, c = values[:, ok].sum(1)
    return {
        "available": int(ok.sum()),
        "center": int(a),
        "inner": int(b),
        "outer": int(c),
    }


def measure(archive, cache, native, refs, library):
    inputs = manifest(MANIFEST)
    old = blocks(ORIGINAL)
    groups = {}
    for grid, _, p in sheets(archive):
        if grid != GRID:
            raise ValueError("Expected full height sampling")
        for edge, a, b, u in crossings(p):
            groups.setdefault(edge, []).append((a, b, u))
    if not groups:
        raise ValueError("No faces cross a height cut")
    # The spatial index spans its queries. Keep only one cut in the index.
    for edge in sorted(groups):
        a, b, u = map(np.vstack, zip(*groups.pop(edge), strict=True))
        d, k = nearest(np.vstack((a, b)), library, refs)
        mid = (a + b) / 2
        mask = summarize(probes(mid, u, cache, inputs, 4))
        high = summarize(probes(mid, u, native, old, 1))
        good = (d.reshape(2, -1) <= 9).all(0)
        same = k[: len(a)] == k[len(a) :]
        result = {
            "cut_z": edge * GRID.dz,
            "faces": len(a),
            **mask,
            **{"native_" + key: val for key, val in high.items()},
            "both3": int(good.sum()),
            "same3": int((good & same).sum()),
        }
        print(result, flush=True)
        yield result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "cache", "original", "refs", "out"]:
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    args = cli.parse_args()
    table(
        args.out,
        list(
            measure(
                args.archive,
                args.cache / "PHerc0139",
                args.original,
                args.refs,
                args.library,
            )
        ),
    )
