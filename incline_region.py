"""Trace an arbitrary block of a surveyed M7 region and export connected patches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bands import REGIONS
from extend_faces import Projector, assemble
from face_audit import seam
from incline import export
from incline_blocks import automatic
from incline_train import weights
from march_local import March
from mates import table
from repair import read_mesh
from survey import ROOT, checksums, volume


def mask(row, cache, corner, fetch=False):
    """Read a 768-voxel block and bounded halo. Keep missing context blank."""
    corner = np.asarray(corner)
    if corner.shape != (3,) or not np.issubdtype(corner.dtype, np.integer):
        raise ValueError("Expected an XYZ block index")
    offset = corner[::-1] - np.array(row["zyx"])
    if np.any(offset < 0) or np.any(offset >= row["blocks"]):
        raise ValueError("Block is outside survey box")
    origin = corner[::-1] * 192 - 64
    v = volume(row, cache, checksums(ROOT / "survey-blocks.csv"), fetch)
    low = np.array(row["zyx"]) * 192
    src = np.maximum(0, origin - low)
    dst = np.maximum(0, low - origin)
    size = np.minimum(np.array(v.shape) - src, 320 - dst)
    if (size < 192).any():
        raise ValueError("Truncated survey box")

    def block(start):
        return tuple(slice(a, a + b) for a, b in zip(start, size, strict=True))

    out = np.zeros((320, 320, 320), "u1")
    out[block(dst)] = v[block(src)] > 0
    return origin[::-1] * 4, out


def trace(
    scroll, cache, corner, model, kernel, project, dest, limit=3, stride=48, fetch=False
):
    if dest.exists():
        raise FileExistsError(dest)
    if limit < 1:
        raise ValueError("Request at least one export")
    origin, v = mask(REGIONS[scroll], cache, corner, fetch)
    grids = [g for _, _, g in automatic(v, origin, model, kernel, stride)]
    if not grids:
        raise ValueError("No supported patches")
    items = []
    for g, report in assemble(grids, project):
        if report["added"]:
            edges = seam(grids[report["index"]], g)
            if not len(edges) or not np.all((edges >= 7.99) & (edges <= 11.32)):
                raise ValueError("Invalid seam")
        items.append((report, g))
    # Export the largest continuous areas by node count. Retain the full set
    # in a compact archive with stable zero-based identifiers.
    dest.mkdir(parents=True)
    with (dest / "surfaces.npz").open("xb") as f:
        np.savez_compressed(f, **{f"piece-{i:05}": g for i, (_, g) in enumerate(items)})
    table(dest / "growth.csv", [row for row, _ in items])
    source = {
        "scroll": scroll,
        "scan": REGIONS[scroll]["scan"],
        "block_xyz": list(map(int, corner)),
        "stride": stride,
    }
    (dest / "region.json").write_text(json.dumps(source, indent=2) + "\n")
    ranked = sorted(
        items, key=lambda item: item[0]["initial"] + item[0]["added"], reverse=True
    )
    for row, g in ranked[:limit]:
        target = dest / f"piece-{row['index']:05}"
        export(target, g, scroll, grown=bool(row["added"]))
        saved, _ = read_mesh(target, native=False)
        if not np.array_equal(saved, g):
            raise ValueError("TIFXYZ round trip differs")
    return len(items), sum(row["added"] > 0 for row, _ in items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll", choices=REGIONS)
    for field in ("cache", "model", "dest", "march", "project"):
        p.add_argument(field, type=Path)
    p.add_argument("--block", required=True, nargs=3, type=int, metavar=("X", "Y", "Z"))
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--stride", type=int, default=48)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing survey mask blocks for this scroll",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    n, extended = trace(
        args.scroll,
        args.cache,
        args.block,
        weights(args.model),
        March(args.march),
        Projector(args.project),
        args.dest,
        args.limit,
        args.stride,
        args.fetch,
    )
    print(n, "patches,", extended, "extended")
