"""Recover mask-supported interruptions in ordered M7 surface grids."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numcodecs import blosc

from full_scan import BLOCK, REGIONS_USED, inputs
from radial import Grid, Patch, decode, sheets


def metadata(archive):
    with ZipFile(archive) as z:
        item = json.loads(z.read("index.json"))
    source = item["source"]
    grid = Grid(**item["grid"])
    shape = (
        REGIONS_USED[source["scan"].split()[0]]
        if source["scale"] == 4
        else (10487, 3311, 3311)
    )
    if (
        grid.first_z
        or grid.dz % source["scale"]
        or source["depth"] != shape[0]
        or source["height"] * grid.dz > shape[0] * source["scale"] + grid.dz
    ):
        raise ValueError("Mismatched source grid")
    return grid, source, shape


def pack(archive, cache, index, out):
    """Cache just the required binary Z planes. Verify all source blocks first."""
    grid, source, shape = metadata(archive)
    blosc.set_nthreads(1)
    records = inputs(cache, index, shape)
    stride = grid.dz // source["scale"]
    if BLOCK % stride or sum(map(len, records.values())) != source["blocks"]:
        raise ValueError("Unexpected block inventory or stride")
    h, w = shape[1:]
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    batch = BLOCK // stride
    for row in range(0, source["height"], batch):
        n = min(batch, source["height"] - row)
        slab = np.zeros((n, h, (w + 7) // 8), np.uint8)
        for f, y, x in records[row // batch]:
            dst = slab[
                :,
                y * BLOCK : (y + 1) * BLOCK,
                x * (BLOCK // 8) : (x + 1) * (BLOCK // 8),
            ]
            raw = decode(f)[
                : n * stride : stride, : dst.shape[1], : min(BLOCK, w - x * BLOCK)
            ]
            dst[:] = np.packbits(raw >= 128, axis=2)
        (out / str(row)).write_bytes(
            blosc.compress(slab, typesize=1, clevel=1, shuffle=0, cname=b"lz4")
        )
    (out / "grid.json").write_text(
        json.dumps({"grid": vars(grid), "source": source, "shape": shape})
    )


def raster(archive):
    grid, source, _ = metadata(archive)
    r = np.zeros((source["height"], source["turns"] * grid.angles), np.uint16)
    for _, _, p in sheets(archive, allow_strips=True):
        h, w = p.radius.shape
        dst = r[p.row : p.row + h, p.column : p.column + w]
        keep = p.radius != 0
        if ((dst != 0) & keep & (dst != p.radius)).any():
            raise ValueError("Conflicting values on overlapping strips")
        np.copyto(dst, p.radius, where=keep)
    return r


class Kernel:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve(strict=True)))
        i, p, d = ct.c_int, ct.c_void_p, ct.c_double
        self.lib.mend.argtypes = [p, p, i, i, i, i, p, i, i, i, i, d, d, i, i]
        self.lib.face_area.argtypes = [p, i, i, i, i, p]

    def repair(self, r, g, source, shape, packed, passes=5):
        info = json.loads((packed / "grid.json").read_bytes())
        if info != {"grid": vars(g), "source": source, "shape": list(shape)}:
            raise ValueError("Wrong planes")
        if (
            r.dtype != np.uint16
            or not r.flags.c_contiguous
            or not r.flags.writeable
            or r.shape != (source["height"], source["turns"] * g.angles)
        ):
            raise ValueError("Expected a writable, continuous radius grid")
        added = np.zeros_like(r, dtype="u1")
        scale = source["scale"]
        batch = BLOCK // (g.dz // scale)
        h, w = shape[1:]
        for row in range(0, len(r), batch):
            n = min(batch, len(r) - row)
            buf = blosc.decompress((packed / str(row)).read_bytes())
            if len(buf) != n * h * ((w + 7) // 8):
                raise ValueError("Invalid mask dimensions")
            if not self.lib.mend(
                r.ctypes.data,
                added.ctypes.data,
                *r.shape,
                g.angles,
                g.dz,
                buf,
                w,
                h,
                row,
                n,
                g.cx,
                g.cy,
                scale,
                passes,
            ):
                raise ValueError("Invalid repair geometry")
        return added

    def areas(self, r, g):
        r = np.ascontiguousarray(r, dtype="u2")
        if r.ndim != 2 or min(r.shape) < 2:
            raise ValueError("Empty surface")
        out = np.empty((r.shape[0] - 1, r.shape[1] - 1), dtype="f8")
        if not self.lib.face_area(
            r.ctypes.data, *r.shape, g.angles, g.dz, out.ctypes.data
        ):
            raise ValueError("Invalid grid")
        out *= (g.voxel_um / 10000) ** 2
        return out


def store(path, g, source, r, added):
    """Write unbroken UV coordinates in seekable one-turn chunks, right edge exclusive."""
    with ZipFile(path, "x", compression=8, compresslevel=1) as z:
        z.writestr(
            "grid.json",
            json.dumps(
                {
                    "grid": vars(g),
                    "source": source,
                    "encoding": "uint16le eighth voxel radius, uint8 insertion pass; zero radius is missing",
                }
            ),
        )
        for t in range(source["turns"]):
            sl = np.s_[:, t * g.angles : (t + 1) * g.angles]
            z.writestr(f"{t}.r", r[sl].astype("<u2", copy=False).tobytes())
            z.writestr(f"{t}.pass", added[sl].tobytes())


def turns(path):
    with ZipFile(path) as z:
        meta = json.loads(z.read("grid.json"))
        g = Grid(**meta["grid"])
        s = meta["source"]
        for i in range(s["turns"]):
            r = np.frombuffer(z.read(f"{i}.r"), "<u2").reshape(s["height"], g.angles)
            p = np.frombuffer(z.read(f"{i}.pass"), "u1").reshape(r.shape)
            if ((p != 0) & (r == 0)).any():
                raise ValueError("Unlocated repair")
            yield g, i, r, p


def build(archive, packed, library, out, passes=5):
    kernel = Kernel(library)
    grid, source, shape = metadata(archive)
    r = raster(archive)
    added = kernel.repair(r, grid, source, shape, packed, passes)
    store(out, grid, source, r, added)
    return np.count_nonzero(r), np.count_nonzero(added)


def extract(path, first, stop, out):
    """Export an interval in global UV columns, possibly across slot boundaries."""
    from repair import write_mesh

    if first < 0 or stop - first < 2:
        raise ValueError("Choose at least two columns")
    blocks = []
    for grid, t, r, _ in turns(path):
        x = grid.angles * t
        if stop <= x:
            break
        if first < x + grid.angles:
            blocks.append(r[:, max(0, first - x) : stop - x])
    if not blocks or sum(a.shape[1] for a in blocks) != stop - first:
        raise ValueError("Columns outside the grid")
    with ZipFile(path) as z:
        source = json.loads(z.read("grid.json"))["source"]
    surface = Patch(0, first, np.column_stack(blocks)).xyz(grid)
    write_mesh(
        out,
        surface,
        {"volume_id": source["scan"].split()[-1], "voxel_size": grid.voxel_um},
        scale=1 / grid.dz,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("repair")
    for k in ("archive", "cache", "index", "library", "packed", "out"):
        run.add_argument(k, type=Path)
    run.add_argument("--check", type=Path)
    sub = commands.add_parser("extract")
    sub.add_argument("path", type=Path)
    sub.add_argument("first", type=int)
    sub.add_argument("stop", type=int)
    sub.add_argument("out", type=Path)
    a = p.parse_args()
    if a.command == "repair":
        pack(a.archive, a.cache, a.index, a.packed)
        print(build(a.archive, a.packed, a.library, a.out))
        if a.check:
            from mates import table
            from ribbon_score import withheld

            table(
                a.check,
                [
                    dict(
                        scan=a.out.stem,
                        **withheld(Kernel(a.library), a.archive, a.packed),
                    )
                ],
            )
    else:
        extract(a.path, a.first, a.stop, a.out)
