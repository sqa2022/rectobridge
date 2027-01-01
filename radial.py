"""Trace unseeded papyrus surfaces on a stack of radial M7 slices."""

import argparse
import ctypes as ct
import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label

from repair import write_mesh

SIDE = 192
MAX_RADII = 12288
SCAN = "20250728140407"
MICRONS = 9.362


@dataclass(frozen=True)
class Grid:
    first_z: int
    dz: int = 8
    angles: int = 1024
    cx: float = 3050
    cy: float = 3500
    voxel_um: float = MICRONS

    def __post_init__(self):
        if not (0 <= self.first_z < 1e7 and 0 < self.dz <= 192 and self.dz % 2 == 0):
            raise ValueError("Use a nonnegative first Z and an even Z step")
        if not (
            4 <= self.angles <= 16384
            and 0 < self.voxel_um <= 100
            and np.isfinite([self.cx, self.cy]).all()
        ):
            raise ValueError("Invalid sampling grid")


@dataclass
class Patch:
    row: int
    column: int
    radius: np.ndarray  # uint16 in eighths of a voxel, zero for a hole

    def xyz(self, grid):
        r = self.radius.astype("f4") / 8
        t = np.arange(self.column, self.column + r.shape[1]) * (2 * np.pi / grid.angles)
        z = grid.first_z + np.arange(self.row, self.row + r.shape[0])[:, None] * grid.dz
        coords = np.stack(
            np.broadcast_arrays(grid.cx + r * np.sin(t), grid.cy + r * np.cos(t), z),
            axis=2,
        )
        coords[r == 0] = -1
        return coords.astype("f4")


def area_cm2(xyz, voxel_um=MICRONS):
    """Area of both triangles in each complete cell, using the NW–SE diagonal."""
    mask = xyz[..., 2] > 0
    ok = mask[:-1, :-1] & mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]
    a = xyz[:-1, :-1][ok]
    diagonal = xyz[1:, 1:][ok] - a
    area = sum(
        np.linalg.norm(np.cross(diagonal, b[ok] - a), axis=1).sum(dtype=np.float64)
        for b in (xyz[:-1, 1:], xyz[1:, :-1])
    )
    return float(area * 0.5 * (voxel_um / 10000) ** 2)


class Kernels:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        ptr, num = ct.c_void_p, ct.c_int
        self.lib.reslice.argtypes = [
            ptr,
            num,
            num,
            num,
            ct.c_double,
            ct.c_double,
            num,
            num,
            num,
            ptr,
        ]
        self.lib.collect.argtypes = [ptr] + [num] * 6 + [ptr]
        self.lib.reslice.restype = self.lib.collect.restype = num

    def sample(self, volume, xy, angles, radii, scale):
        """Read a stack of binary (0,255) planes, packed from the most significant bit."""
        if (
            volume.ndim != 3
            or volume.dtype != np.uint8
            or not 0 < angles <= 32768
            or not 0 < radii <= MAX_RADII
            or radii % 8
            or scale not in (1, 2, 4)
        ):
            raise ValueError("Invalid mask or polar extent")
        raw = np.ascontiguousarray(volume)
        out = np.empty((len(raw), angles, radii // 8), np.uint8)
        if not self.lib.reslice(
            raw.ctypes.data, *raw.shape, *xy, angles, radii, scale, out.ctypes.data
        ):
            raise ValueError("Check grid size and centre inside the crop")
        return out

    def trace(self, packed, grid, minimum=400, *, cost_limit=58, capacity=90):
        """Return connected sets of (site, twice-radius) pairs."""
        if (
            packed.ndim != 3
            or packed.dtype != np.uint8
            or len(packed) % 2
            or packed.shape[1] != 2 * grid.angles
            or not 1 <= packed.shape[2] <= MAX_RADII // 8
            or not 1 <= minimum <= 2**30
            or not 0 <= cost_limit <= 255
            or not 1 <= capacity <= 256
        ):
            raise ValueError("Expected a byte-packed grid with midpoint rays")
        h, w = len(packed) // 2, grid.angles
        if not 1 <= h * w <= 4_000_000:
            raise ValueError("Split a large mask into shorter slabs")
        raw = np.ascontiguousarray(packed)
        rows = np.empty((h * w * capacity, 3), np.int32)
        n = self.lib.collect(
            raw.ctypes.data,
            h,
            w,
            raw.shape[2] * 8,
            cost_limit,
            minimum,
            len(rows),
            rows.ctypes.data,
        )
        if n == -2:
            raise ValueError(
                "Peak buffer full. Use a smaller radial extent or increase capacity."
            )
        if n < 0:
            raise RuntimeError("Could not assemble charts. Try a smaller crop.")
        if n == 0:
            return []
        cuts = np.flatnonzero(np.diff(rows[:n, 0])) + 1
        return np.split(rows[:n, 1:], cuts)


def regularize(r):
    """Two short infill steps and a bounded surface correction in chart coordinates."""
    observed = np.isfinite(r)
    for _ in range(2):
        p = np.pad(r, 1, constant_values=np.nan)
        field = np.stack(
            [
                p[i : i + len(r), j : j + r.shape[1]]
                for i in range(3)
                for j in range(3)
                if (i, j) != (1, 1)
            ]
        )
        candidate = np.isnan(r) & (np.isfinite(field).sum(0) >= 4)
        if not candidate.any():
            break
        near = field[:, candidate]
        agree = np.abs(near - np.nanmedian(near, axis=0)) < 12
        count = agree.sum(0)
        r[candidate] = np.where(
            count >= 4, np.where(agree, near, 0).sum(0) / count.clip(1), np.nan
        )
    valid = np.isfinite(r)
    weight = valid * 0.3 + observed * 0.7
    mean = gaussian_filter(np.nan_to_num(r) * weight, 0.6, mode="constant")
    mean /= gaussian_filter(weight, 0.6, mode="constant").clip(0.001)
    r[valid] += np.clip(mean[valid] - r[valid], -2, 2)
    # Two vertices in the same chart can meet again after a long detour.
    # Break steep shortcuts before reconstructing any faces.
    cut = np.zeros(r.shape, bool)
    for axis in (0, 1):
        d = np.abs(np.diff(r, axis=axis)) > 18
        view = np.moveaxis(cut, axis, 0)
        view[:-1] |= np.moveaxis(d, axis, 0)
        view[1:] |= np.moveaxis(d, axis, 0)
    r[cut] = np.nan
    return r


def connected(r):
    """Yield separate components of edge-adjacent, four-corner faces."""
    mask = np.isfinite(r)
    faces = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, 1:] & mask[1:, :-1]
    ids, n = label(faces)
    if not n:
        return
    counts = np.bincount(ids.ravel())
    for i, (y, x) in enumerate(find_objects(ids), 1):
        # A handful of cells cannot make a usable patch.
        if counts[i] < 16:
            continue
        same = ids[y, x] == i
        valid = np.zeros((same.shape[0] + 1, same.shape[1] + 1), bool)
        for dy, dx in product((0, 1), repeat=2):
            valid[dy : dy + len(same), dx : dx + same.shape[1]] |= same
        patch = r[y.start : y.stop + 1, x.start : x.stop + 1]
        yield y.start, x.start, np.where(valid, patch, 0)


def patches(groups, grid, min_cm2=0.3):
    for points in groups:
        y, x = divmod(points[:, 0], grid.angles)
        row, col = int(y.min()), int(x.min())
        r = np.full((y.max() - row + 1, x.max() - col + 1), np.nan, "f4")
        r[y - row, x - col] = points[:, 1] * 0.5
        for dr, dc, radii in connected(regularize(r)):
            fixed = np.rint(radii * 8)
            if fixed.max() > np.iinfo(np.uint16).max:
                raise ValueError("Surface exceeds the 16-bit chart radius")
            patch = Patch(row + dr, col + dc, fixed.astype("<u2"))
            area = area_cm2(patch.xyz(grid), grid.voxel_um)
            if area >= min_cm2:
                yield patch, area


def save(path, grid, items, source, *, multi_turn=False):
    records = []
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for i, (patch, area) in enumerate(items):
            name = f"sheet-{i:04d}"
            r = patch.radius
            # Adjacent rows typically differ by only a few eighths of a voxel.
            delta = np.diff(r, axis=0, prepend=np.zeros_like(r[:1])).astype("<u2")
            z.writestr(name + ".bin", delta.tobytes())
            records.append(
                {
                    "name": name,
                    "row": patch.row,
                    "column": patch.column,
                    "shape": r.shape,
                    "vertices": int(np.count_nonzero(r)),
                    "cm2": area,
                }
            )
        meta = {
            "format": "radial-strips-u16-v1" if multi_turn else "radial-u16-v1",
            "grid": asdict(grid),
            "source": source,
            "sheets": records,
            "cm2": sum(x["cm2"] for x in records),
        }
        z.writestr("index.json", json.dumps(meta, indent=1) + "\n")
    return meta


def sheets(path, *, allow_strips=False):
    with ZipFile(path) as z:
        meta = json.loads(z.read("index.json"))
        strips = allow_strips and meta["format"] == "radial-strips-u16-v1"
        if not strips and meta["format"] != "radial-u16-v1":
            raise ValueError("Unknown chart format")
        grid = Grid(**meta["grid"])
        turns = 1
        if strips:
            turns = meta.get("source", {}).get("turns", 128)
            if type(turns) is not int or not 1 <= turns <= 384:
                raise ValueError("Invalid turn count")
        for i, item in enumerate(meta["sheets"]):
            h, w = item["shape"]
            if (
                item["name"] != f"sheet-{i:04d}"
                or item["row"] < 0
                or item["column"] < 0
                or min(h, w) < 2
                or item["column"] + w > grid.angles * turns
                or h * w > (16_000_000 if strips else 4_000_000)
            ):
                raise ValueError("Invalid chart extent")
            entry = z.getinfo(item["name"] + ".bin")
            if entry.file_size != 2 * h * w:
                raise ValueError("Invalid chart size")
            d = np.frombuffer(z.read(entry), "<u2").reshape(h, w)
            yield (
                grid,
                item,
                Patch(item["row"], item["column"], d.cumsum(axis=0, dtype=np.uint16)),
            )


def export(path, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for grid, item, patch in sheets(path, allow_strips=True):
        xyz = patch.xyz(grid)
        write_mesh(dest / (item["name"] + ".tifxyz"), xyz, scale=1 / grid.dz)


def credit():
    return {
        "scan": "PHerc0139 " + SCAN,
        "source": "https://github.com/ScrollPrize/open-data",
        "authors": "Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026)",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "changes": "Resampled M7 prediction, linked radial peaks, smoothed and quantized geometry.",
    }


def decode(file):
    from numcodecs import blosc

    data = file.read_bytes()
    if not data:
        return np.zeros((SIDE,) * 3, "u1")
    return np.frombuffer(blosc.decompress(data), "u1").reshape((SIDE,) * 3)


def level_one(cache, fetch=False, level_zero=None):
    """Read 96³ bricks in a 192³-chunked level-one Zarr.
    Local level-zero chunks can substitute by decimation along all axes.
    """
    from prepare import get
    from ripple import M7

    url = M7.removesuffix("/0") + "/1"
    if fetch:
        cache.mkdir(exist_ok=True, parents=True)

    @lru_cache(12)
    def load(key):
        f = cache / "_".join(map(str, key))
        if not f.exists():
            if not fetch:
                raise FileNotFoundError(f)
            data = get(url + "/" + "/".join(map(str, key)))
            with f.open("xb") as out:
                out.write(data)
        return decode(f)

    def read(key):
        if level_zero is not None:
            f = level_zero / "_".join(map(str, key))
            if f.is_file():
                return decode(f)[::2, ::2, ::2]
        k = tuple(int(a // 2) for a in key)
        corner = [int(a % 2) * 96 for a in key]
        return load(k)[tuple(slice(x, x + 96) for x in corner)]

    return read


def crop(read, lo, hi, j):
    """One slab of a rectangular crop. Pad the first and last slab with zeros."""
    slab = np.zeros((96, hi[1] - lo[1], hi[2] - lo[2]), "u1")
    for y, x in product(
        *[range(a // 96, (b + 95) // 96) for a, b in zip(lo[1:], hi[1:])]
    ):
        start = np.array([j, y, x]) * 96
        a = np.maximum(start, lo)
        b = np.minimum(start + 96, hi)

        def cut(origin, a=a, b=b):
            return tuple(slice(l, r) for l, r in zip(a - origin, b - origin))

        slab[cut([j * 96, *lo[1:]])] = read((j, y, x))[cut(start)]
    return slab


def box_mask(kernel, read, origin, size, center):
    lo = np.array(origin) // 2
    hi = lo + np.array(size) // 2
    slabs = range(lo[0] // 96, (hi[0] + 95) // 96)
    grid = Grid(int(slabs.start * 192), cx=center[0], cy=center[1])
    xy = np.array(center) / 2 - lo[:0:-1]
    samples = []
    for j in slabs:
        vol = crop(read, lo, hi, j)
        samples.append(
            kernel.sample(vol[:: grid.dz // 4], xy, grid.angles * 2, 1792, 2)
        )
    return grid, np.concatenate(samples)


BOXES = {28: (4608, 2816, 1792), 39: (2816, 2560, 1792)}
SIZE = (2560, 1536, 2560)


def build_box(kernel, cache, out, number, fetch=False, level_zero=None):
    read = level_one(cache, fetch, level_zero)
    grid, packed = box_mask(kernel, read, BOXES[number], SIZE, (3050, 3500))
    groups = kernel.trace(packed, grid)
    src = dict(credit(), level=1, origin_zyx=BOXES[number], size_zyx=SIZE)
    return save(out, grid, patches(groups, grid), src)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("box", help="Trace a PHerc0139 benchmark box")
    b.add_argument("number", choices=BOXES, type=int)
    b.add_argument("cache", type=Path, help="PHerc0139 level-one M7 chunks")
    b.add_argument("archive", type=Path)
    b.add_argument("--library", type=Path, required=True)
    b.add_argument("--fetch", action="store_true")
    b.add_argument("--level-zero", type=Path)
    e = sub.add_parser("export", help="Expand a compact archive to TIFXYZ")
    e.add_argument("archive", type=Path)
    e.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.action == "export":
        export(a.archive, a.dest)
        return
    from numcodecs import blosc

    blosc.set_nthreads(1)
    t = time.monotonic()
    if a.archive.exists():
        raise FileExistsError(a.archive)
    meta = build_box(
        Kernels(a.library), a.cache, a.archive, a.number, a.fetch, a.level_zero
    )
    print(
        f"{len(meta['sheets'])} sheets, {meta['cm2']:.2f} cm^2, {time.monotonic() - t:.2f} s"
    )


if __name__ == "__main__":
    main()
