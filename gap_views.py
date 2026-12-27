"""Reconstruct section overlays at exported patches, with the same count for both fits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from head_to_head import source
from prepare import Volume
from repair import read_mesh
from review import contrast
from turn_render import section, texture

# Lower winding, count, grid row and column, half-widths of XY crop, texture radius.
# Use the overlap of the released meshes and the available raw scan.
WINDOWS = [
    (46, 1, 237, 148, 88, 60, 14),
    (46, 2, 66, 361, 44, 40, 1),
    (40, 1, 244, 167, 44, 40, 2),
    (48, 1, 95, 89, 44, 40, 2),
    (55, 1, 253, 87, 44, 40, 3),
    (56, 1, 80, 240, 60, 48, 2),
    (58, 1, 231, 432, 88, 60, 3),
    (46, 1, 182, 140, 60, 48, 0),
]


class Local:
    def __init__(self, root, fetch=False):
        if not fetch and not (root / "PHerc0139" / ".zarray").is_file():
            raise FileNotFoundError("Prepare a PHerc0139 cache or run with --fetch")
        self.fetch = fetch
        self.ct = source("PHerc0139", root)
        self.end = self.ct.end

    def read(self, key):
        x, y, z = key
        path = self.ct.cache / f"{z}_{y}_{x}"
        if not path.exists() and not self.fetch:
            raise FileNotFoundError(path)
        return self.ct.read(key)


def render(index, clear, refs, volume, ct, pairs, out):
    import between

    from gap_survey import probes

    a, k, y, x, dx, dy, radius = WINDOWS[index]
    r, bits, _ = probes(a, refs, volume, pairs, [])
    old = between.solve(r, np.unpackbits(bits, axis=1), k).estimate
    trials = [r.surface(row) for row in old.T]
    for j in range(1, k + 1):
        path = clear / f"clear-w{a:03}-w{a + 1:03}-k{k}-layer{j}.tifxyz"
        g = read_mesh(path, native=False)[0]
        assert g[y, x, 2] > 0
        trials.append(g)
    anchors = [r.surface(np.zeros_like(r.width)), r.surface(r.width)]
    pt = np.rint(trials[k][y, x]).astype(int)
    lo = pt - np.array([dx, dy, 8])
    if radius == 0:
        # The anomalous point is twelve voxels from the edge of cached scan coverage.
        lo[:2] = [4608, 3840]
    hi = lo + np.array([2 * dx + 1, 2 * dy + 1, 17])
    with ThreadPoolExecutor(4) as workers:
        stack = Volume.crop(ct, lo, hi, workers)
    result = {"stack": contrast(stack), "lo": lo, "pt": pt}
    if radius:
        q = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
        mask = np.ones((2 * radius + 1,) * 2, bool)
        assert all((g[q][..., 2] > 0).all() for g in trials)
        result["texture"] = contrast(
            np.stack([texture(ct, g[q].astype("f4"), mask, 20)[0] for g in trials])
        )
    box = np.s_[max(y - 14, 0) : y + 15, max(x - 14, 0) : x + 15]
    for j, mesh in enumerate(trials + anchors):
        for i in range(len(stack)):
            result[f"m{j}z{i}"] = section(mesh[box], int(lo[2] + i), lo[:2])
    np.savez_compressed(out / f"cut-{index}.npz", **result)
    print(index, pt, flush=True)


def main():
    from gap_survey import CachedVolume

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clear", "refs", "m7", "chunks", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--fetch", action="store_true", help="Fetch missing raw CT blocks")
    p.add_argument("--only", type=int, nargs="+")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ct = Local(args.chunks, args.fetch)
    volume = CachedVolume(args.m7)
    for index in args.only or range(len(WINDOWS)):
        render(index, args.clear, args.refs, volume, ct, args.pairs, args.out)


if __name__ == "__main__":
    main()
