"""Score connectivity across storage boundaries. A shared corner alone is insufficient."""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from mates import table
from ribbon import Kernel, metadata, raster, turns


class Components:
    def __init__(self):
        self.parent = [0]
        self.bounds = [[0, 0, 0.0]]
        self.last = None
        self.faces = 0

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def append(self, areas, x):
        labels, n = ndi.label(areas > 0)
        self.faces += int(np.count_nonzero(labels))
        mass = np.bincount(labels.ravel(), weights=areas.ravel(), minlength=n + 1)
        offset = len(self.parent) - 1
        for i, (_, sl) in enumerate(ndi.find_objects(labels), 1):
            self.parent.append(offset + i)
            self.bounds.append([sl.start + x, sl.stop + x, mass[i]])
        # Consecutive area tiles come from overlapping radius tiles with
        # exactly one column in common. Both faces have the same edge.
        if self.last is not None:
            a, b = self.last, labels[:, 0]
            ok = (a != 0) & (b != 0)
            for left, right in set(zip(a[ok].tolist(), b[ok].tolist())):
                l, r = self.find(left), self.find(offset + right)
                if l == r:
                    continue
                lo, hi, m = self.bounds[l]
                start, stop, v = self.bounds[r]
                self.bounds[l] = [min(lo, start), max(hi, stop), m + v]
                self.parent[r] = l
        self.last = np.where(labels[:, -1] > 0, labels[:, -1] + offset, 0)

    def stats(self, angles):
        parts = [b for i, b in enumerate(self.bounds) if i and i == self.parent[i]]
        lo, hi, area = max(parts, key=lambda t: t[2], default=(0, 0, 0))
        return {
            "components": len(parts),
            "faces": self.faces,
            "cm2": round(sum(p[2] for p in parts), 4),
            "largest_cm2": round(area, 4),
            "largest_start": lo,
            "largest_end": hi,
            "longest_turns": round(
                max((b - a for a, b, _ in parts), default=0) / angles, 6
            ),
        }


def compare(kernel, path):
    before, after = Components(), Components()
    prev = None
    filled = 0
    n = 0
    for grid, t, r, added in turns(path):
        n += int(np.count_nonzero(r))
        filled += int(np.count_nonzero(added))
        if prev is not None:
            r = np.column_stack([prev[0], r])
            added = np.column_stack([prev[1], added])
        prev = r[:, -1].copy(), added[:, -1].copy()
        x = max(t * grid.angles - 1, 0)
        area = kernel.areas(r, grid)
        after.append(area, x)
        patch = added > 0
        area[patch[:-1, :-1] | patch[1:, :-1] | patch[1:, 1:] | patch[:-1, 1:]] = 0
        before.append(area, x)
    return [
        dict(method=method, sites=sites, **obj.stats(grid.angles))
        for method, sites, obj in (
            ("joined", n - filled, before),
            ("repaired", n, after),
        )
    ]


def withheld(kernel, archive, packed):
    """Remove two consecutive columns in every 97, prior to any repair."""
    g, source, shape = metadata(archive)
    r = raster(archive)
    columns = np.flatnonzero(np.isin(np.arange(r.shape[1]) % 97, [47, 48]))
    original = r[:, columns].copy()
    r[:, columns] = 0
    kernel.repair(r, g, source, shape, packed)
    pred = r[:, columns]
    valid = (original > 0) & (pred > 0)
    err = np.abs(original[valid].astype("i4") - pred[valid]) / 8
    return {
        "withheld": int(np.count_nonzero(original)),
        "recovered": len(err),
        "within3": int(np.sum(err <= 3)),
        "above8": int(np.sum(err > 8)),
        "median": float(np.median(err)) if len(err) else None,
        "p95": float(np.percentile(err, 95)) if len(err) else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("ribbons", nargs="+", type=Path)
    a = p.parse_args()
    k = Kernel(a.library)
    table(a.out, [dict(scan=f.stem, **row) for f in a.ribbons for row in compare(k, f)])
