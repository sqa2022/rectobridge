"""Extend selected meshes in the base frame and audit each new seam."""

import argparse
from pathlib import Path

import numpy as np

from join import boundaries, extend, write
from mates import grids, table
from seam_test import ROOT, inputs


def measure(a, b, c, *, offset_grid=False, collar=False):
    xyz, added, offset, step = extend(a, b, c, offset_grid=offset_grid, collar=collar)
    old = xyz[tuple(map(slice, offset, offset + a.shape[:2]))]
    valid = a[:, :, 2] > 0
    if not np.array_equal(old[valid], a[valid]):
        raise RuntimeError("Base moved")
    base = (xyz[:, :, 2] > 0) & ~added
    lengths = np.concatenate(
        [np.linalg.norm(xyz[p] - xyz[q], axis=1) for p, q in boundaries(added, base)]
    )
    if len(lengths) < 12 or lengths.min() < 1 or lengths.max() > 3:
        raise RuntimeError("Broken seam")
    return (xyz, added, offset, step), {
        "added": int(added.sum()),
        "step": step,
        "seam": len(lengths),
        "low": lengths.min(),
        "median": np.median(lengths),
        "high": lengths.max(),
    }


def build(
    source,
    pairs,
    archive,
    out,
    export=None,
    select=None,
    *,
    offset_grid=False,
    collar=False,
):
    rows = []
    study = [
        (i, r, c)
        for i, r, c, _ in inputs(pairs, archive)
        if select is None or i in select
    ]
    if select and len(study) != len(set(select)):
        raise ValueError("Unknown pair")
    for idx, meta, a, b in grids(source, [r for _, r, _ in study]):
        i, r, c = study[idx]
        summary = {
            "pair": i,
            "a": r["a"],
            "b": r["b"],
            "voxel": meta["voxel_um"],
            "base": int((a[:, :, 2] > 0).sum()),
            "donor": int((b[:, :, 2] > 0).sum()),
            "added": 0,
            "step": "",
            "seam": 0,
            "low": "",
            "median": "",
            "high": "",
            "result": "",
        }
        try:
            raw, metrics = measure(a, b, c, offset_grid=offset_grid, collar=collar)
        except ValueError as error:
            summary["result"] = str(error)
        else:
            summary.update(metrics, result="candidate")
            if export is not None:
                write(
                    export / f"RB-{i:04}.tifxyz",
                    *raw,
                    {},
                    [r["a"], r["b"]],
                    collar=collar,
                )
        rows.append(summary)
        if len(rows) % 50 == 0:
            print(len(rows), flush=True)
    table(out, sorted(rows, key=lambda r: r["pair"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=Path, default=ROOT / "seam-pairs.csv")
    p.add_argument("--archive", type=Path, default=ROOT / "seam-contacts.npz")
    p.add_argument("--export", type=Path)
    p.add_argument("--select", type=int, nargs="+")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offset", action="store_true", help="Try staggered grids first")
    mode.add_argument(
        "--collar", action="store_true", help="Allow locally verified seams"
    )
    a = p.parse_args()
    build(
        a.source,
        a.pairs,
        a.archive,
        a.out,
        a.export,
        a.select,
        offset_grid=a.offset,
        collar=a.collar,
    )
