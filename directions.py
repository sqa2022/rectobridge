"""Compare area-weighted agreement with Lasagna normals on a fixed sample of blocks."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numcodecs import blosc

from band_score import public_grids
from cross_band import charts
from mates import table
from prepare import HOST, get
from tower_score import surfaces

BAND = "PHerc0800_z5376-6912"
BASE = (
    HOST
    + "PHerc0800/representations/predictions/lasagna/20250521135224-lasagna-20260419180421/PHerc0800_"
)
SIDE = 32


def sample(shift=False):
    """One random 128-cube from each padded 8 by 8 tile at every height."""
    rng = np.random.default_rng(87213)
    mask = np.zeros((54, 80, 80), bool)
    z, y, x = np.indices((12, 10, 10)).reshape(3, -1)
    dy, dx = rng.integers(0, 8, (2, len(z)))
    if shift:
        dy, dx = (dy + 4) % 8, (dx + 4) % 8
    mask[z + 42, y * 8 + dy, x * 8 + dx] = True
    return mask


def channel(cache, key, axis, fetch):
    file = cache / (axis + "_" + "_".join(map(str, key)))
    if not file.exists():
        if not fetch:
            raise FileNotFoundError(file)
        try:
            b = get(BASE + axis + ".ome.zarr/2/" + "/".join(map(str, key)))
        except FileNotFoundError:
            b = b""
        if b and len(blosc.decompress(b)) != SIDE**3:
            raise ValueError("Unexpected normal block")
        with file.open("xb") as f:
            f.write(b)
    b = file.read_bytes()
    return (
        np.frombuffer(blosc.decompress(b), "u1").reshape((SIDE,) * 3)
        if b
        else np.zeros((SIDE,) * 3, "u1")
    ), hashlib.sha256(b).hexdigest()


def neighbours(p):
    valid = (p > 0).all(-1) & np.isfinite(p).all(-1)
    interior = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )
    return np.where(interior)


def select(charts, mask):
    chosen = []
    for chart in charts:
        y, x = neighbours(chart)
        y, x = y + 1, x + 1
        q = (chart[y, x, ::-1] / 4).astype(int)
        cells = q // SIDE
        keep = (cells < mask.shape).all(1) & (cells[:, 0] >= 42)
        keep[keep] = mask[tuple(cells[keep].T)]
        if not keep.any():
            continue
        y, x = y[keep], x[keep]
        normal = np.cross(
            chart[y, x + 1].astype(float) - chart[y, x - 1],
            chart[y + 1, x].astype(float) - chart[y - 1, x],
        )
        chosen.append(np.column_stack((q[keep], normal)))
    if not chosen:
        return {}
    rows = np.concatenate(chosen)
    keys = rows[:, :3].astype(int) // SIDE
    codes = np.ravel_multi_index(keys.T, mask.shape)
    order = codes.argsort(kind="stable")
    return {
        tuple(keys[g[0]]): rows[g]
        for g in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    }


def score(rows, nx, ny):
    if rows is None:
        return [0] * 4
    loc = tuple((rows[:, :3].astype(int) % SIDE).T)
    raw = np.column_stack((nx[loc], ny[loc]))
    valid = (raw > 0).any(1)
    xy = (raw.astype(float) - 128) / 127
    normals = np.column_stack((xy, np.sqrt((1 - (xy**2).sum(1)).clip(0))))
    v = rows[:, 3:]
    weights = np.linalg.norm(v, axis=1) / 4
    prod = 4 * weights * np.linalg.norm(normals, axis=1)
    dot = abs((normals * v).sum(1))
    aligned = valid & (dot >= prod * np.cos(np.deg2rad(15)))
    return [
        len(v),
        *map(float, (weights.sum(), weights[valid].sum(), weights[aligned].sum())),
    ]


def grade(groups, cache, fetch):
    keys = sorted(set().union(*groups.values()))
    if fetch:
        cache.mkdir(exist_ok=True, parents=True)

    def read(key):
        nx, hx = channel(cache, key, "nx", fetch)
        ny, hy = channel(cache, key, "ny", fetch)
        r = dict(zip("zyx", map(int, key), strict=True), nx=hx, ny=hy)
        for name, data in groups.items():
            for field, value in zip(
                ("n", "area", "valid", "along"),
                score(data.get(key), nx, ny),
                strict=True,
            ):
                r[name + "_" + field] = value
        return r

    with ThreadPoolExecutor(8) as executor:
        for i, r in enumerate(executor.map(read, keys)):
            if i % 100 == 0:
                print(i, len(keys), flush=True)
            yield r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "archive", "cache", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--shift", action="store_true")
    cli.add_argument("--tiles", type=Path)
    cli.add_argument("--extended", type=Path)
    a = cli.parse_args()
    mask = sample(a.shift)
    groups = {
        "peer": select(public_grids(a.release, BAND), mask),
        "radial": select(surfaces(a.archive), mask),
    }
    if a.tiles:
        groups["tiles"] = select(charts(a.tiles, "PHerc0800"), mask)
    if a.extended:
        groups["extended"] = select(charts(a.extended, "PHerc0800"), mask)
    rows = list(grade(groups, a.cache, a.fetch))
    table(a.out, rows)
    for name in groups:
        n, area, valid, along = [
            sum(row[name + "_" + key] for row in rows)
            for key in ("n", "area", "valid", "along")
        ]
        print(name, n, area, valid, along, valid / area, along / valid, flush=True)
