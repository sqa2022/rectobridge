"""Measure seam midpoints on the original M7 mask and on automatic traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from height_check import probes, summarize
from mates import table
from radial import sheets
from radial_audit import Distances
from radial_scan import GRID, MANIFEST, blocks
from repair import read_mesh

ROOT = Path(__file__).parent


def edges(labels, k):
    """Pairs in source order, with the outer winding first."""
    cells = []
    for axis in (0, 1):
        s = labels.swapaxes(0, axis)
        for sign in (1, -1):
            src = s[::sign]
            pos = np.column_stack(np.nonzero((src[:-1] == k) & (src[1:] == k + 1)))
            if sign < 0:
                pos[:, 0] = len(s) - 1 - pos[:, 0]
            pairs = np.stack((pos, pos + [sign, 0]), axis=1)
            cells.append(pairs if axis == 0 else pairs[..., ::-1])
    return np.concatenate(cells)


def crossings(folder):
    info = json.loads((folder / "source.json").read_text())
    names = info["sources"]
    xyz, _ = read_mesh(folder, native=False)
    with np.load(folder / "source.npz", allow_pickle=False) as data:
        labels = data["owner"]
    if not np.array_equal(xyz[..., 2] > 0, labels > 0):
        raise ValueError("Unexpected empty addresses")
    for k in range(1, len(names)):
        ij = edges(labels, k)
        yield names[k - 1], names[k], xyz[ij[..., 0], ij[..., 1]]


def compare(links, cache, library):
    if not links:
        raise ValueError("No exported seams")
    edges = np.concatenate([q for _, _, q in links])
    mid = edges.mean(axis=1)
    unit = mid - [GRID.cx, GRID.cy, 0]
    unit[:, 2] = 0
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    mask = probes(mid, unit, cache, blocks(MANIFEST), 1)
    with Distances(library, edges.reshape(-1, 3), limit=8) as dist:
        for k, (grid, _, p) in enumerate(sheets(ROOT / "results/radial-scan.zip")):
            if grid != GRID:
                raise ValueError("Expected the original PHerc0139 radial sweep")
            dist.update(p.xyz(grid), k)
        near = (dist.d2.reshape(-1, 2) <= 9).all(axis=1)
        same = dist.nearest[::2] == dist.nearest[1::2]
    return mask.T, near, same


def measure(folder, cache, library):
    links = [link for d in sorted(folder.glob("strip-*")) for link in crossings(d)]
    mask, near, same = compare(links, cache, library)
    offset = 0
    for a, b, points in links:
        part = slice(offset, offset + len(points))
        yield dict(
            left=a,
            right=b,
            edges=len(points),
            **summarize(mask[part].T),
            both3=int(near[part].sum()),
            same3=int((near[part] & same[part]).sum()),
        )
        offset += len(points)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "library", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    table(args.output, list(measure(args.folder, args.cache, args.library)))
