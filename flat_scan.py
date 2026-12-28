"""Render a rectangular crop of a flat map from the original CT blocks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from helix_flat import expand
from leaves import infer, interpolate, render
from radial import Patch, sheets


def inverse(uv, step, left, top, height, width):
    """Invert the saved bilinear map. Require sub-pixel agreement on return."""
    if min(step, height, width) < 1 or height * width > 4_000_000:
        raise ValueError("Expected up to four million pixels and positive scale")
    b = np.asarray(uv, dtype=float)
    if b.ndim != 3 or b.shape[0] != 2 or min(b.shape[1:]) < 2:
        raise ValueError("Expected 2 by rows by columns")
    h, w = b.shape[1:]
    # A single nearest-control lookup per 8 by 8 block suffices to start Newton.
    gy, gx = np.mgrid[0:height:8, 0:width:8]
    tree = cKDTree(b.reshape(2, -1).T)
    _, ix = tree.query(np.stack([left + gx + 3.5, top + gy + 3.5], -1))
    for base in range(0, height, 48):
        y, x = np.mgrid[base : min(height, base + 48), :width]
        ry, rx = np.divmod(ix[y // 8, x // 8], w)
        rx, ry = rx.astype(float), ry.astype(float)
        for _ in range(6):
            i = np.minimum(ry.astype(int), h - 2)
            j = np.minimum(rx.astype(int), w - 2)
            u, v = rx - j, ry - i
            a = b[:, i, j]
            dx = b[:, i, j + 1] - a
            dy = b[:, i + 1, j] - a
            mixed = b[:, i + 1, j + 1] - a - dx - dy
            px, py = a + u * dx + v * dy + u * v * mixed
            ex, ey = x + left - px, y + top - py
            ax, ay = dx + v * mixed
            bx, by = dy + u * mixed
            det = ax * by - ay * bx
            if (det <= 0).any():
                raise ValueError("Folded map")
            rx = np.clip(rx + (ex * by - ey * bx) / det, 0, w - 1)
            ry = np.clip(ry + (ey * ax - ex * ay) / det, 0, h - 1)
        ok = np.hypot(ex, ey) < 0.001
        yield base, ry * step, rx * step, ok


def addresses(uv, step, centre, shape):
    x, y = expand(uv, step, *centre)
    h, w = shape
    out = np.zeros((2, h, w), dtype="f")
    mask = np.zeros(shape, bool)
    for k, yy, xx, ok in inverse(uv, step, x - w // 2, y - h // 2, h, w):
        mask[k : k + len(yy)] = ok
        out[:, k : k + len(yy)] = yy, xx
    return out, mask


def surface(patch, grid, rc, mask):
    """Same surface and orientation as the mesh. Reject pixels bordering holes."""
    extent = np.array(patch.radius.shape)
    coords = rc[:, mask]
    if coords.size == 0:
        raise ValueError("Window misses the strip")
    y0, x0 = np.maximum(0, np.floor(coords.min(1)).astype(int) - 5)
    y1, x1 = np.minimum(extent, np.ceil(coords.max(1)).astype(int) + 6)
    if y1 <= y0 or x1 <= x0 or (y1 - y0) * (x1 - x0) > 3_000_000:
        raise ValueError("Requested window is out of bounds or too wide")
    local = Patch(patch.row + y0, patch.column + x0, patch.radius[y0:y1, x0:x1])
    g = local.xyz(grid)
    pos, normal, valid = interpolate(g, np.arange(len(g)), np.arange(g.shape[1]))
    indices = rc - np.array([y0, x0], dtype="f")[:, None, None]

    def sample(field):
        return np.stack(
            [map_coordinates(v, indices, order=1) for v in field.transpose(2, 0, 1)], -1
        )

    ok = mask & (map_coordinates(valid.astype("f"), indices, order=1) > 0.99999)
    n = sample(normal)
    length = np.linalg.norm(n, axis=2)
    ok &= length > 0.2
    n /= np.maximum(length[..., None], 1e-6)
    return sample(pos), n, ok


def from_blocks(cache, pos, normal, ok):
    """Use small local boxes. Missing blocks or incomplete profiles stay blank."""
    shape = ok.shape
    result = np.zeros((21, *shape), "u1")
    valid = np.zeros(shape, bool)
    for y in range(0, shape[0], 256):
        for x in range(0, shape[1], 256):
            sl = np.s_[y : y + 256, x : x + 256]
            p, n, hit = pos[sl], normal[sl], ok[sl]
            if not hit.any():
                continue
            lo = np.floor((p[hit].min(0) - 12) / 128).astype(int)
            hi = np.floor((p[hit].max(0) + 12) / 128).astype(int) + 1
            if np.prod(hi - lo) > 150:
                raise ValueError("Surface extends outside the tile budget")
            tile = np.zeros(tuple((hi - lo)[::-1] * 128), "u1")
            loaded = np.zeros_like(tile)
            for brick in np.ndindex(tuple((hi - lo)[::-1])):
                f = cache / "_".join(map(str, lo[::-1] + brick))
                if not f.is_file() or f.with_suffix(".fill").exists():
                    continue
                target = tuple(slice(128 * i, 128 * (i + 1)) for i in brick)
                tile[target] = np.fromfile(f, "u1").reshape((128,) * 3)
                loaded[target] = 1
            if not loaded.any():
                continue
            a = p - lo.astype("f") * 128
            # A byte result would round a partially missing stencil up to one.
            for d in range(-10, 11):
                hit = hit & (
                    map_coordinates(
                        loaded,
                        (a + d * n).transpose(2, 0, 1)[::-1],
                        order=1,
                        output=np.float32,
                    )
                    == 1
                )
            if not hit.any():
                continue
            try:
                slab, keep = render(tile, lo * 128, p, n, hit)
            except ValueError as e:
                if str(e).startswith("No complete CT"):
                    continue
                raise
            result[(slice(None), *sl)] = slab
            valid[sl] = keep
    if not valid.any():
        raise ValueError("Missing CT for this crop")
    return result, valid


def run(folder, cache, output, windows, weights=None):
    reader = None
    if weights:
        import torch
        from reader_v5 import load_reader

        torch.set_num_threads(4)
        reader = load_reader(str(weights), "cpu")
    output.mkdir(parents=True, exist_ok=True)
    for i, (grid, _, p) in enumerate(sheets(folder / "strips.zip", allow_strips=True)):
        if i > max(w[0] for w in windows):
            break
        for no, y, x, h, w in windows:
            if i != no:
                continue
            target = output / f"{i}-{y}-{x}-{h}-{w}.npz"
            if target.exists():
                raise FileExistsError(target)
            with np.load(folder / f"uv-{i:02}.npz") as m:
                if tuple(m["shape"]) != p.radius.shape:
                    raise ValueError("UV map and strip disagree")
                rc, inside = addresses(m["uv"], int(m["step"]), (y, x), (h, w))
            pos, n, hit = surface(p, grid, rc, inside)
            slab, valid = from_blocks(cache, pos, n, hit)
            print(
                target,
                "pixels on mesh, with CT",
                int(hit.sum()),
                int(valid.sum()),
                flush=True,
            )
            data = {
                "valid": valid,
                "texture": slab[10],
                "xyz": np.where(valid[..., None], pos, -1),
            }
            if reader is not None:
                ink = infer(reader, slab)
                data["ink"] = np.where(valid, ink, 0).astype("f")
            with target.open("xb") as f:
                np.savez_compressed(f, **data)
            print("saved", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--window",
        nargs=5,
        type=int,
        action="append",
        required=True,
        metavar=("STRIP", "ROW", "COL", "HEIGHT", "WIDTH"),
    )
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    run(args.folder, args.cache, args.output, args.window, args.weights)
