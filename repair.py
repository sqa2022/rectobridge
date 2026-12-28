"""Bridge a missing or mis-traced band in a Volume Cartographer surface."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from bridge import CONTEXT, banks, bounds, frame, sample
from geometry import predict
from refine import solve
from review import write_review

WEIGHTS = Path(__file__).with_name("bridge.npz")


def read_mesh(folder, *, native=True):
    meta = json.loads((folder / "meta.json").read_bytes())
    if meta.get("format") != "tifxyz" or (native and not np.allclose(meta["scale"], [0.5, 0.5])):
        raise ValueError("Use a TIFXYZ grid sampled every two voxels (scale [0.5, 0.5])")
    grid = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], -1).astype(np.float32)
    if grid.ndim != 3:
        raise ValueError("Expected three single-channel coordinate planes")
    h, w = grid.shape[:2]
    good = (
        (grid[..., 2] > 0)
        & (grid[..., 0] >= 0)
        & (grid[..., 1] >= 0)
        & np.isfinite(grid).all(axis=-1)
    )
    if (folder / "mask.tif").exists():
        mask = tifffile.imread(folder / "mask.tif")
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape[0] % h or mask.shape[1] % w:
            raise ValueError("Expected an integer multiple of the grid for mask.tif")
        good &= (
            (mask >= 255).reshape(h, mask.shape[0] // h, w, mask.shape[1] // w).all(axis=(1, 3))
        )
    grid[~good] = -1
    return grid, meta


def write_mesh(folder, grid, parent=None, *, scale=0.5, compression=None):
    """Export a fresh geometry-only segment. Never copy stale derived channels."""
    valid = grid[grid[..., 2] > 0]
    if not len(valid) or not np.isfinite(grid).all():
        raise ValueError("Cannot export empty or nonfinite mesh")
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "scale": [scale, scale],
        "uuid": folder.name,
        "bbox": [valid.min(0).tolist(), valid.max(0).tolist()],
    }
    if parent:
        for field in ("volume", "volume_id", "volpkg", "voxel_size"):
            if field in parent:
                meta[field] = parent[field]
    folder.mkdir(parents=True, exist_ok=False)
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(
            folder / f"{axis}.tif",
            grid[..., k].astype(np.float32),
            metadata=None,
            compression=compression,
        )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def ct_from_zarr(path, centre, normal):
    import zarr

    arr = zarr.open(str(path), mode="r")
    if not hasattr(arr, "shape"):
        arr = arr["0"]
    if len(arr.shape) != 3 or np.dtype(arr.dtype) != np.uint8:
        raise ValueError("Expected a z,y,x CT array")
    lo, hi = bounds(centre, normal)
    if np.any(lo < 0) or np.any(hi > arr.shape[::-1]):
        raise ValueError("Profile exceeds the available volume")
    crop = arr[tuple(slice(i, j) for i, j in zip(lo[::-1], hi[::-1], strict=False))]
    return sample(crop, lo, centre, normal)


def repair(grid, rect, direction, weights, volume=None, replace=False, review=None):
    x, y, w, h = rect
    if direction not in ("x", "y"):
        raise ValueError("Choose x or y for the tracing direction")
    g = grid if direction == "x" else grid.transpose(1, 0, 2)
    if direction == "y":
        x, y, w, h = y, x, h, w
    if (
        w not in (32, 64, 96)
        or h < 2
        or min(y, x - CONTEXT) < 0
        or y + h > len(g)
        or x + w + CONTEXT > g.shape[1]
    ):
        raise ValueError(
            "Select 32, 64 or 96 nodes across the gap with 8 intact nodes on each side"
        )
    if volume is not None and w != 64:
        raise ValueError("The CT solver is calibrated for width 64")
    strip = g[y : y + h, x - CONTEXT : x + w + CONTEXT]
    left, right = banks(strip, w)
    if not replace and np.any(strip[:, CONTEXT:-CONTEXT, 2] > 0):
        raise ValueError(
            "Selection includes intact nodes. Pass --replace to retrace this rectangle"
        )
    with np.load(weights) as parameters:
        kernel = parameters[str(w)]
    if review is not None and volume is None:
        raise ValueError("A CT volume is required for the visual review")
    if volume is None:
        points = predict(left, right, kernel)
    else:
        _, centre, normal = frame(left, right, w)
        image = ct_from_zarr(volume, centre, normal)
        points = solve(strip, kernel, image)
    if not np.isfinite(points).all() or points.min() < 0 or points[..., 2].min() <= 0:
        raise ValueError("Invalid proposed coordinates")
    if review is not None:
        write_review(review, strip, kernel, image, points)
    result = g.copy()
    result[y : y + h, x : x + w] = points
    return result if direction == "x" else result.transpose(1, 0, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rect", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    p.add_argument("--along", choices=("x", "y"), default="x")
    p.add_argument("--volume", type=Path, help="Level-0 uint8 CT Zarr or OME-Zarr group")
    p.add_argument(
        "--replace", action="store_true", help="Retrace valid nodes inside the selected rectangle"
    )
    p.add_argument("--review", type=Path, help="Save a standalone HTML view of the CT fit")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    grid, meta = read_mesh(a.input)
    fixed = repair(grid, a.rect, a.along, a.weights, a.volume, a.replace, a.review)
    write_mesh(a.output, fixed, meta)
    print(f"Wrote {a.rect[2] * a.rect[3]} proposed vertices to {a.output}")


if __name__ == "__main__":
    main()
