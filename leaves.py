"""Read successive sheets on a common fan of rays through a masked CT volume."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from radial import sheets

# The numbers on the left index the comparison turns. The inputs are the
# numbered charts in radial-scan.zip, before either external mesh filter.
CHARTS = {43: 453, 44: 436, 45: 65, 46: 37, 47: 38, 48: 378, 49: 18, 50: 317}
ROOT = Path(__file__).parent / "results"
SCAN = ROOT / "radial-scan.zip"


@dataclass(frozen=True)
class Window:
    row: int = 463
    column: int = 107
    rows: int = 80
    columns: int = 65
    du: int = 14

    def samples(self, grid):
        return np.arange(
            self.rows * grid.dz, dtype="f4"
        ) / grid.dz + self.row, np.arange(
            self.columns * self.du, dtype="f4"
        ) / self.du + self.column

    def rays(self, grid, step=1):
        z = grid.first_z + self.row * grid.dz + np.arange(0, self.rows * grid.dz, step)
        angle = (
            (self.column + np.arange(0, self.columns * self.du, step) / self.du)
            * 2
            * np.pi
            / grid.angles
        )
        return z, angle


def interpolate(g, ys, xs, skip=1):
    """Extend boundary normals across missing samples. Preserve the mask."""
    valid = g[:, :, 2] > 0
    if not valid.any():
        raise ValueError("Empty surface")
    index = distance_transform_edt(~valid, return_indices=True, return_distances=False)
    g = g[tuple(index)]
    sigma = 0.85 * skip
    a = gaussian_filter(g, (sigma, sigma, 0))
    n = np.cross(np.gradient(a, axis=1), np.gradient(a, axis=0))
    n /= np.maximum(0.00001, np.linalg.norm(n, axis=-1, keepdims=True))
    y, x = np.meshgrid(ys, xs, indexing="ij")

    def interp(field):
        return np.stack(
            [
                map_coordinates(plane, (y, x), order=1)
                for plane in field.transpose(2, 0, 1)
            ],
            -1,
        )

    ok = map_coordinates(valid.astype("f4"), (y, x), order=1) > 0.99999
    p, d = interp(g), interp(n)
    length = np.linalg.norm(d, axis=-1, keepdims=True)
    ok &= length[..., 0] > 0.00001
    return p, d / np.maximum(0.00001, length), ok


def chart(archive, number, window):
    for j, (grid, _, patch) in enumerate(sheets(archive)):
        if j != number:
            continue
        ys, xs = window.samples(grid)
        if len(ys) * len(xs) > 2_500_000 or min(len(ys), len(xs)) < 1:
            raise ValueError("Use positive windows of up to 2.5 megapixels")
        return interpolate(patch.xyz(grid), ys - patch.row, xs - patch.column)
    raise ValueError(f"Missing chart {number}")


def bounds(points, pad=15):
    lo = np.floor(points.min(0) - pad).astype(int) // 128
    hi = np.floor(points.max(0) + pad).astype(int) // 128 + 1
    if np.any(lo < 0) or np.prod(hi - lo) > 750:
        raise ValueError("Use a smaller window inside the CT")
    return lo, hi


def bricks(lo, hi):
    for idx in np.ndindex(tuple((hi - lo)[::-1])):
        yield tuple(idx + lo[::-1]), tuple(slice(i * 128, (i + 1) * 128) for i in idx)


def crop(cache, points):
    lo, hi = bounds(points)
    volume = np.zeros(tuple((hi - lo)[::-1] * 128), "u1")
    for key, s in bricks(lo, hi):
        file = cache / "_".join(map(str, key))
        if file.is_file():
            volume[s] = np.fromfile(file, "u1").reshape((128,) * 3)
    return volume, lo * 128


def render(volume, origin, p, n, ok):
    """Sample the same 21 layers at each point, in level-zero voxel units."""
    slab = np.stack(
        [
            map_coordinates(
                volume, (p - origin + t * n).transpose(2, 0, 1)[::-1], order=1
            )
            for t in range(-10, 11)
        ]
    )
    keep = ok & (np.sum(slab > 0, axis=0) >= 20)
    if not keep.any():
        raise ValueError("No complete CT profiles in this window")
    slab[:, ~keep] = 0
    return slab, keep


def infer(reader, slab, device="cpu"):
    from reader_v5 import read_slab

    ink, _ = read_slab(
        reader, slab, device=device, reverse=False, batch_size=1, passes=1, overlap=0.25
    )
    return ink


def fitted(radius, window, grid):
    """XYZ at three subdivisions per initial grid edge."""
    if (
        radius.shape != (window.rows * 3 + 1, window.columns * 3 + 1)
        or not (np.isfinite(radius) & (radius > 0)).all()
    ):
        raise ValueError("Invalid stack radii")
    t = (window.column + np.arange(radius.shape[1]) / 3) * 2 * np.pi / grid.angles
    z = (
        grid.first_z
        + window.row * grid.dz
        + np.arange(radius.shape[0])[:, None] * (grid.dz / 3)
    )
    return np.stack(
        np.broadcast_arrays(
            grid.cx + radius * np.sin(t), grid.cy + radius * np.cos(t), z
        ),
        -1,
    ).astype("f4")


def refined(radius, window, grid):
    mesh = fitted(radius, window, grid)
    y = np.arange(window.rows * grid.dz, dtype="f4") * 3 / grid.dz
    x = np.arange(window.columns * window.du, dtype="f4") * 3 / window.du
    return interpolate(mesh, y, x, skip=3)


def read_one(reader, cache, archive, number, window, device, radius=None):
    if radius is None:
        p, n, ok = chart(archive, number, window)
    else:
        p, n, ok = refined(radius, window, next(sheets(archive))[0])
    if not ok.any():
        raise ValueError(f"Chart {number} misses the window")
    volume, origin = crop(cache, p[ok])
    slab, valid = render(volume, origin, p, n, ok)
    return infer(reader, slab, device), valid, slab[10]


def main():
    import torch
    from reader_v5 import load_reader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="Directory of 128-cubed z_y_x CT blocks"
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, default=SCAN)
    parser.add_argument("--fit", type=Path, help="Joint ring fit from leaf_bind.py")
    parser.add_argument("--charts", nargs="+", type=int, default=list(CHARTS.values()))
    parser.add_argument(
        "--box",
        nargs=4,
        type=int,
        metavar=("ROW", "COLUMN", "ROWS", "COLUMNS"),
        default=(463, 107, 80, 65),
    )
    parser.add_argument(
        "--du", type=int, default=14, help="Rendered pixels per angular interval"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    window = Window(*args.box, args.du)
    args.out.mkdir(exist_ok=True, parents=True)
    model = load_reader(args.weights, args.device)
    radii = (
        [None] * len(args.charts)
        if args.fit is None
        else np.load(args.fit, allow_pickle=False)
    )
    for j, r in zip(args.charts, radii, strict=True):
        name = args.out / f"chart-{j:04}.npz"
        if name.exists():
            raise FileExistsError(name)
        ink, ok, texture = read_one(
            model, args.cache, args.archive, j, window, args.device, r
        )
        np.savez_compressed(name, ink=ink, ok=ok, surface=texture)
        print(name, int(ok.sum()), flush=True)


if __name__ == "__main__":
    main()
