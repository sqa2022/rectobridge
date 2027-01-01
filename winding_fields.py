"""Compare a primary turn with its fitted surface in the same field of the scan."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from join_scan import crop, fetch, keys, sample, url
from rim import SCROLLS
from turn_test import reference
from winding_view import section

SPAN = 64


def cells(g):
    v = g[..., 2] > 0
    return v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]


def choose(scan, source, root):
    # At the middle turn find an intact neighbourhood around a damaged area.
    turn = int(np.median(SCROLLS[scan][3]))
    key = f"{scan}_t{turn:03}"
    a = reference(source, key) * 0.25
    b = reference(root, key) * 0.25
    old = cells(a)
    new = cells(b).reshape(len(old), 2, old.shape[1], 2).mean((1, 3))
    base = uniform_filter(old.astype(float), SPAN, mode="constant")
    added = uniform_filter(new - old, SPAN, mode="constant")
    y, x = np.indices(old.shape)
    live = (base > 0.85) & old & (y >= SPAN // 2) & (x >= SPAN // 2)
    live &= (y + SPAN // 2 <= old.shape[0]) & (x + SPAN // 2 <= old.shape[1])
    if not live.any():
        raise ValueError("No intact field")
    # Resolve ties independently of floating point summation order.
    y, x = np.nonzero(live & (added >= added[live].max() - 1e-10))
    i = np.argmin((y - len(old) / 2) ** 2 + (x - old.shape[1] / 2) ** 2)
    top, left = int(y[i]) - SPAN // 2, int(x[i]) - SPAN // 2

    def part(q, k):
        return q[
            top * k : (top + SPAN) * k + 1, left * k : (left + SPAN) * k + 1
        ].copy()

    return key, top, left, part(a, 1), part(b, 2)


def tiles(g):
    step = 1024 // (len(g) - 1)
    for y in range(0, 1024, 32):
        for x in range(0, 1024, 32):
            r, c = y // step, x // step
            h = 32 // step
            p = g[r : r + h + 1, c : c + h + 1]
            ok = cells(p)
            if not ok.any():
                continue
            used = np.zeros(p.shape[:2], bool)
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
                used[i : i + h, j : j + h] |= ok
            q = p[used]
            low = np.floor(q.min(0)).astype(int) - 5
            high = np.ceil(q.max(0)).astype(int) + 5
            if (high - low).max() > 300:
                raise ValueError("Broken patch")
            yield y, x, p, ok, step, low, high


def project(cache, scan, g):
    result = np.full((1024, 1024), np.nan, "f")
    for y, x, p, ok, step, lo, hi in tiles(g):
        tile = crop(cache, scan, lo, hi)
        row, col = np.nonzero(np.repeat(np.repeat(ok, step, 0), step, 1))
        i, j = row // step, col // step
        u = ((col % step + 0.5) / step)[:, None]
        v = ((row % step + 0.5) / step)[:, None]
        a, b, c, d = p[i, j], p[i, j + 1], p[i + 1, j], p[i + 1, j + 1]
        ac = a + v * (c - a)
        bd = b + v * (d - b)
        xyz = ac + u * (bd - ac)
        normal = np.cross(bd - ac, (c - a) * (1 - u) + (d - b) * u)
        normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=1, keepdims=True))
        result[y + row, x + col] = np.max(
            [sample(tile, xyz + k * normal, lo) for k in range(-3, 4)], axis=0
        )
    return result


def run(scan, source, root, cache, dest, download=False):
    name, row, col, a, b = choose(scan, source, root)
    centre = np.rint(a[SPAN // 2, SPAN // 2]).astype(int)
    lo = centre - [512, 512, 0]
    hi = centre + [511, 511, 0]
    blocks = set()
    for surface in (a, b):
        for *_, l, h in tiles(surface):
            blocks.update(keys(l, h))
    surface_blocks = blocks.copy()
    blocks.update(keys(lo, hi))
    print(
        scan,
        name,
        row,
        col,
        centre,
        cells(a).mean(),
        cells(b).mean(),
        len(blocks),
        flush=True,
    )
    if download:
        fetch(cache, scan, blocks, 3, 0.9)
    if (cache / scan / "origin.txt").read_text().strip() != url(scan):
        raise ValueError("Wrong volume")
    # Zarr stores empty parts of the masked XY background as implicit zero.
    fill = {
        k
        for k in blocks
        if (cache / scan / "_".join(map(str, k))).with_suffix(".fill").exists()
    }
    if fill & surface_blocks:
        raise ValueError(f"Empty block at the surface {fill & surface_blocks}")
    raw = crop(cache, scan, lo, hi)[0]
    old, new = (project(cache, scan, g) for g in (a, b))
    low, high = np.nanpercentile(np.stack([old, new]), [1, 99.7])

    def view(q):
        p = (
            np.nan_to_num((q - low) * 255 / max(1, high - low))
            .clip(0, 255)
            .astype("u1")
        )
        return np.repeat(p[..., None], 3, 2)

    # Both XY images use the same slice and intensity scale.
    p, q = np.percentile(raw, [0.5, 99.8])
    cut = np.repeat(
        ((raw - p) * 255 / max(1, q - p)).clip(0, 255).astype("u1")[..., None], 3, 2
    )
    out = Image.new("RGB", (2060, 2060), "white")
    for i, (g, tex, colour) in enumerate(
        [(a, old, (255, 176, 50)), (b, new, (48, 232, 206))]
    ):
        xy = cut.copy()
        points = section(g, centre, centre[2], radius=512)
        drawn = view(tex)
        for x, y, u, v in points:
            for image, i0, j0 in [
                (xy, x, y),
                (drawn, u * 1024 / (len(g) - 1), v * 1024 / (len(g) - 1)),
            ]:
                jj, ii = round(j0), round(i0)
                image[max(0, jj - 2) : jj + 3, max(0, ii - 2) : ii + 3] = colour
        out.paste(Image.fromarray(drawn), (i * 1036, 0))
        out.paste(Image.fromarray(xy), (i * 1036, 1036))
    dest.mkdir(exist_ok=True, parents=True)
    out.save(dest / (scan + "-field.jpg"), quality=95, subsampling=0)
    info = {
        "turn": name,
        "row": row,
        "column": col,
        "xyz_l2": centre.tolist(),
        "blocks": len(blocks),
        "empty_background_blocks": len(fill),
        "coverage": [np.isfinite(m).mean() for m in (old, new)],
        "source": url(scan),
    }
    (dest / (scan + "-field.json")).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", choices=["PHerc1451", "PHerc0332"])
    for key in ("primary", "fused", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    run(a.scan, a.primary, a.fused, a.cache, a.out, a.fetch)
