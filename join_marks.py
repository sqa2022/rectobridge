"""Paired CT spot checks near the VOLUTA author's published defect locations."""

import argparse
import csv
from pathlib import Path

import numpy as np

from join_angle import angles
from join_ply import chart
from join_scan import crop, fetch, keys
from join_sites import centres
from rim import SCROLLS
from selvage import unit


def groups(root, scan, annotation):
    with annotation.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["in_this_version"] == "yes"]
    for turn in sorted({r["turn"] for r in rows}):
        labels = [r for r in rows if r["turn"] == turn]
        xyz, _, valid = chart(root, scan + "_" + turn)
        ij = np.stack(np.nonzero(valid), axis=1)
        corners = np.stack(
            [xyz[ij[:, 0] + i, ij[:, 1] + j] for i, j in np.ndindex(2, 2)], axis=1
        )
        middle = corners.mean(1)
        pitch = SCROLLS[scan][2]
        targets = np.array([[int(r[k]) for k in "xyz"] for r in labels])
        for row, point in zip(labels, targets, strict=True):
            dist = np.linalg.norm(middle - point, axis=1) / pitch
            ids = np.argsort(dist, kind="stable")[:9]
            if len(ids) < 9 or dist[ids[-1]] > 5:
                yield turn, row["kind"], None, None
                continue
            src = centres(corners[ids], scan)
            other = None
            for shift in ((0, 24), (0, -24), (24, 0), (-24, 0)):
                d2 = np.sum((ij - ij[ids[0]] - shift) ** 2, axis=1)
                far = np.argsort(d2, kind="stable")[:9]
                if d2[far[-1]] > 25:
                    continue
                # Keep the comparison patch away from every listed site on this turn.
                sep = np.linalg.norm(middle[far, None] - targets, axis=2)
                if np.min(sep) > 12 * pitch:
                    other = centres(corners[far], scan)
                    break
            yield turn, row["kind"], src, other


def boxes(cells):
    low = np.floor(cells.min((0, 1)) - 7).astype(int)
    high = np.ceil(cells.max((0, 1)) + 7).astype(int)
    if np.max(high - low) > 256:
        raise ValueError("Oversized landmark window")
    return low, high


def required(data):
    return set().union(
        *(keys(*boxes(c)) for _, _, a, b in data for c in (a, b) if c is not None)
    )


def score(cache, scan, cells):
    if cells is None:
        return np.nan
    lo, hi = boxes(cells)
    img = crop(cache, scan, lo, hi)
    a, b, c, d = cells.transpose(1, 0, 2)
    p = np.vstack([a + c, a + b]) / 2
    q = np.vstack([b + d, c + d]) / 2
    edge = unit(np.vstack([c - a + d - b, b - a + d - c]))
    n = unit(np.cross(q - p, edge))
    theta = angles(img, lo, p, q, n, edge)
    return np.nanpercentile(theta, 90) if np.isfinite(theta).sum() >= 12 else np.nan


def measure(rows, scan, cache):
    for turn, tag, a, b in rows:
        yield (scan, turn, tag, score(cache, scan, a), score(cache, scan, b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", choices=("PHerc0139", "PHerc1451", "PHerc0332"))
    p.add_argument("maps", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    rows = list(groups(a.maps, a.scan, a.labels))
    if a.download:
        fetch(a.cache, a.scan, required(rows), 6, 1)
    with a.out.open("x", newline="") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(["scan", "turn", "kind", "landmark", "offset"])
        w.writerows(measure(rows, a.scan, a.cache))


if __name__ == "__main__":
    main()
