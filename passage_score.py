"""Follow a hand trace through the local correspondences of a joined strip."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from mates import table


@dataclass
class Runs:
    index: np.ndarray
    cell: np.ndarray
    run: np.ndarray


def segments(folder, names, offsets, radius):
    """A run stays in one chart and advances by at most two cells per sample."""
    starts, ends, tracks = [], [], {}
    count = 0
    for name in names:
        with np.load(folder / (name + ".npz")) as z:
            good = z["mm"] <= radius
            index = z["i"][good]
            cell = np.column_stack((z["y"][good], z["x"][good]))
        if not len(index):
            continue
        split = (np.diff(index) != 1) | (abs(np.diff(cell, axis=0)).max(1) > 2)
        split |= np.isin(index[1:], offsets[1:-1])
        run = count + np.r_[0, split.cumsum()]
        starts.append(index[np.r_[True, split]])
        ends.append(index[np.r_[split, True]])
        count += len(starts[-1])
        tracks[name] = Runs(index, cell, run)
    if not tracks:
        raise ValueError("No measured fibres")
    return np.concatenate(starts), np.concatenate(ends), tracks


def crossings(a, b, contacts, offsets):
    """Require support in both chart coordinates at the point of transfer."""
    target = a.index + 1
    j = np.searchsorted(b.index, target).clip(max=len(b.index) - 1)
    pick = np.flatnonzero((b.index[j] == target) & ~np.isin(target, offsets))
    if not len(pick):
        return
    coords = np.column_stack((a.cell[pick], b.cell[j[pick]]))
    dist, _ = cKDTree(contacts).query(coords, p=np.inf, distance_upper_bound=2.1)
    for i in pick[dist <= 2]:
        yield int(a.index[i]), int(a.run[i]), int(b.run[j[i]])


def transfers(root, links, tracks, offsets):
    for link in links:
        a = tracks.get(link["left"])
        b = tracks.get(link["right"])
        if a is None or b is None:
            continue
        contacts = np.load(root / link["coords"])
        yield from crossings(a, b, contacts, offsets)
        yield from crossings(b, a, contacts[:, [2, 3, 0, 1]], offsets)


def extend(starts, events):
    """Sweep in sample order. Simultaneous crossings read the same previous state."""
    first = starts.copy()
    pending = []
    previous = None
    for t, src, dest in sorted(events):
        if previous != t:
            for target, start in pending:
                first[target] = min(first[target], start)
            pending.clear()
        pending.append((dest, first[src]))
        previous = t
    for target, start in pending:
        first[target] = min(first[target], start)
    return first


def span(starts, ends, offsets):
    """Longest run and minimum unsupported changes between consecutive hits.

    Any suffix of a supported interval is also supported. Starting at the
    first uncovered sample, take the interval reaching farthest to the right.
    A run of samples outside the distance gate is counted separately.
    """
    n = len(offsets) - 1
    groups = np.searchsorted(offsets[1:], starts, side="right")
    longest = np.zeros(n, dtype=int)
    np.maximum.at(longest, groups, ends - starts)
    jumps = np.zeros(n, dtype=int)
    order = np.argsort(starts)
    previous = -1
    stop = reach = -1
    for k in order:
        i, j, g = starts[k], ends[k], groups[k]
        if g != previous or i > reach + 1:
            stop = i
            reach = j
        elif i > stop and j > reach:
            stop = reach + 1
            jumps[g] += 1
        reach = max(reach, j)
        previous = g
    return longest, jumps


def score(traces, root, radius):
    record = json.loads((root / "strip.json").read_bytes())
    with np.load(traces / "lengths.npz") as z:
        counts, step = z["counts"], z["steps"]
    offsets = np.r_[0, counts.cumsum()]
    starts, ends, tracks = segments(traces, record["maps"], offsets, radius)
    joined = extend(starts, transfers(root, record["links"], tracks, offsets))
    old, breaks = span(starts, ends, offsets)
    new, remaining = span(joined, ends, offsets)
    if (old > new).any() or (remaining > breaks).any():
        raise AssertionError("Lost a native path")
    hit = np.zeros(offsets[-1], bool)
    for track in tracks.values():
        hit[track.index] = True
    unsupported = np.add.reduceat(~hit, offsets[:-1])
    for i in range(len(counts)):
        yield {
            "fibre": i,
            "samples": int(counts[i]),
            "outside": int(unsupported[i]),
            "length_mm": round(float((counts[i] - 1) * step[i]), 6),
            "native_mm": round(float(old[i] * step[i]), 6),
            "joined_mm": round(float(new[i] * step[i]), 6),
            "native_breaks": int(breaks[i]),
            "joined_breaks": int(remaining[i]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("strip", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--radius", type=float, choices=(0.042, 0.084), default=0.042)
    args = p.parse_args()
    table(args.out, list(score(args.traces, args.strip, args.radius)))
