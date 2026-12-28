"""Remove known interior patches and measure return to the withheld XYZ grid."""

import argparse
from pathlib import Path

import numpy as np
import tifffile

from mates import table
from rim import SCROLLS, Refinement
from turn_test import reference


def hide(eligible):
    """Cut complete 6 by 8 rectangles at fixed sites with a two-node collar."""
    h, w = eligible.shape
    hidden = np.zeros_like(eligible, dtype=bool)
    for y in range(32, h - 7, 64):
        for x in range(32, w - 9, 64):
            if eligible[y - 2 : y + 8, x - 2 : x + 10].all():
                hidden[y : y + 6, x : x + 8] = True
    return hidden


def missing(kernel, pitch, q, hidden):
    masked = q.copy()
    masked[hidden] = -1
    refined, added = kernel.refine(masked, pitch)
    take = hidden & (added > 0)
    distances = np.linalg.norm(refined[::2, ::2][take] - q[take], axis=1)
    return added[take], distances


def run(root, scroll, kernel):
    _, um, pitch, turns = SCROLLS[scroll]
    errors = []
    levels = []
    covered = total = 0
    for i in turns:
        name = f"{scroll}_t{i:03}"
        q = reference(root, name)
        ok = (q > 0).all(-1)
        q[~ok] = -1
        mark = tifffile.imread(root / name / "mark.tif")
        if mark.shape != ok.shape:
            raise ValueError("Mark and coordinates differ in size")
        mask = hide(ok & (mark == 1))
        if mask.any():
            covered += 1
            total += int(mask.sum())
            level, d = missing(kernel, pitch, q, mask)
            levels.append(level)
            errors.append(d * um)
    d = np.concatenate(errors)
    level = np.concatenate(levels)
    for stage in [1, 2, 0]:
        v = d[level == stage] if stage else d
        yield {
            "scroll": scroll,
            "turns_with_cuts": covered,
            "rectangles": total // 48,
            "hidden": total,
            "stage": stage or "both",
            "restored": len(v),
            "within17": int((v <= 17).sum()),
            "within42": int((v <= 42).sum()),
            "median_um": float(np.median(v)),
            "p95_um": float(np.percentile(v, 95)),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument(
        "inputs", type=Path, help="Parent of one source directory per scroll"
    )
    p.add_argument("output", type=Path)
    a = p.parse_args()
    kernel = Refinement(a.library)
    rows = []
    for key in SCROLLS:
        for row in run(a.inputs / key, key, kernel):
            print(row, flush=True)
            rows.append(row)
    table(a.output, rows)
