"""Join exposed ends of winding grids and retain local crossing coordinates."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from passage_edges import boundary, candidates, projection
from passage_input import sheets


def choose(sides, pairs):
    """Require reciprocal support and a unique winner at both ends."""
    by_end = defaultdict(list)
    by_start = defaultdict(list)
    for i, j, fwd, rev in pairs:
        votes = min(len(fwd), len(rev))
        size = min(sides[i].end.exposed.sum(), sides[j].start.exposed.sum())
        if votes >= max(12, 0.1 * size):
            by_end[i].append((votes, j))
            by_start[j].append((votes, i))

    def winners(votes):
        out = {}
        for i, options in votes.items():
            best = sorted(options, reverse=True)
            if len(best) == 1 or best[0][0] >= 2 * best[1][0]:
                out[i] = best[0][1]
        return out

    incoming = winners(by_start)
    links = {i: j for i, j in winners(by_end).items() if incoming.get(j) == i}
    # A scroll is open at its two ends. Leave closed cycles for inspection.
    for start in links.keys() - set(links.values()):
        while start in links:
            yield start, links[start]
            start = links[start]


def overlap(a, b):
    """Project cell centres of b onto a. Charge duplicate area once, on b."""
    if not len(a.rc) or not len(b.rc):
        return np.empty((0, 4), np.int32), np.empty(0, int)
    dist, idx = cKDTree(a.center).query(b.center, k=3, distance_upper_bound=1.25)
    ii, jj = np.nonzero(dist < 1.25)
    ix = idx[ii, jj]
    height, overhang = projection(b.center[ii], b.along[ii], b.down[ii], a, ix)
    hits = (height < 0.12) & (overhang < 0.02)
    found, unique = np.unique(ii[hits], return_index=True)
    other = ix[hits][unique]
    return np.column_stack((a.rc[other], b.rc[found])), found


def regions(edge, cells):
    """Map (row, column) contacts to the components touched on one side."""
    width = int(edge.rc[:, 1].max()) + 1
    keys = edge.rc[:, 0] * width + edge.rc[:, 1]
    order = np.argsort(keys)
    rows = order[np.searchsorted(keys[order], cells[:, 0] * width + cells[:, 1])]
    if not np.array_equal(edge.rc[rows], cells):
        raise ValueError("Contact outside the strip")
    return edge.component[rows]


class Area:
    """Component areas in mm² after removing coincident faces at each seam."""

    def __init__(self, sides):
        self.sizes = {
            (i, k): float(area)
            for i, s in enumerate(sides)
            for k, area in enumerate(s.regions)
            if area
        }
        self.parent = {}

    def find(self, node):
        while node in self.parent:
            node = self.parent[node]
        return node

    def glue(self, i, j, a, b, coords, duplicate):
        for group in np.unique(b.component[duplicate]):
            remove = b.area[duplicate[b.component[duplicate] == group]].sum(dtype=float)
            self.sizes[self.find((j, group))] -= remove
        left, right = regions(a, coords[:, :2]), regions(b, coords[:, 2:])
        for x, y in np.unique(np.column_stack((left, right)), axis=0):
            first = self.find((i, x))
            second = self.find((j, y))
            if first != second:
                self.sizes[first] += self.sizes.pop(second)
                self.parent[second] = first


def assemble(sides, pairs, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = {s.name: {"area": s.area, "pitch": s.pitch} for s in sides}
    if len(rows) != len(sides):
        raise ValueError("Duplicate winding")
    chosen = set(choose(sides, pairs))
    area = Area(sides)
    largest = max(area.sizes.values(), default=0)
    links = []
    for i, j, fwd, rev in pairs:
        if (i, j) not in chosen:
            continue
        a, b = sides[i], sides[j]
        aligned, dup = overlap(a.end, b.start)
        reverse, _ = overlap(b.start, a.end)
        coords = np.unique(
            np.vstack((fwd, rev, aligned, reverse[:, [2, 3, 0, 1]])), axis=0
        )
        duplicate = float(b.start.area[dup].sum(dtype=float))
        area.glue(i, j, a.end, b.start, coords, dup)
        filename = f"seam-{len(links):03d}.npy"
        np.save(out / filename, coords)
        links.append(
            {
                "left": a.name,
                "right": b.name,
                "coords": filename,
                "forward": len(fwd),
                "reverse": len(rev),
                "overlap": len(aligned),
                "duplicate": duplicate,
            }
        )
    data = {
        "maps": rows,
        "links": links,
        "native_largest_mm2": largest,
        "joined_largest_mm2": max(area.sizes.values(), default=0),
        "unique_mm2": sum(area.sizes.values()),
    }
    (out / "strip.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def build(surfaces, out, seed=617):
    sides = [boundary(s) for s in surfaces]
    np.random.default_rng(seed).shuffle(sides)
    return assemble(sides, list(candidates(sides)), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan")
    p.add_argument("unit", type=float, help="Native voxel size in microns")
    p.add_argument("out", type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=617)
    args = p.parse_args()
    build(sheets(args.archives, args.scan, args.unit / 1000), args.out, args.seed)
