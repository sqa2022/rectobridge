"""Join M7 charts into unseeded strips, retaining the origin of each sample."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

from helix_graph import assign
from mates import table
from radial import Patch, area_cm2, connected, credit, save, sheets
from radial_scan import FIRST, GRID, MANIFEST, RADII, SIDE, STOP, blocks, lattice, slab
from repair import write_mesh

HEIGHT = (STOP - FIRST) * SIDE // GRID.dz
ARCHIVE = Path(__file__).parent / "results" / "radial-scan.zip"


class Kernel:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        p, i = ct.c_void_p, ct.c_int
        self.lib.ordered.argtypes = [p, i, i]
        self.lib.complete.argtypes = [p, i, i, i, p, i]
        self.lib.ordered.restype = self.lib.complete.restype = i

    @staticmethod
    def check(data, ndim):
        if (
            data.ndim != ndim
            or data.dtype != np.float32
            or not data.flags.c_contiguous
            or not data.flags.writeable
            or data.size > 2**31 - 1
            or not data.size
            or not np.isfinite(data).all()
            or data.min() < 0
            or data.max() > 8191
        ):
            raise ValueError("Need writable, contiguous, nonnegative float32 radii")

    def order(self, data):
        self.check(data, 3)
        n, h, w = data.shape
        result = self.lib.ordered(data.ctypes.data, n, h * w)
        if result < 0:
            raise ValueError("Bad turn count or extent")
        return result

    def complete(self, r, mask):
        self.check(r, 2)
        if (
            mask.ndim != 3
            or mask.shape[0] != len(r)
            or mask.dtype != np.uint8
            or not mask.flags.c_contiguous
        ):
            raise ValueError("Expected a packed mask with one plane per row")
        result = self.lib.complete(
            r.ctypes.data, *r.shape, mask.shape[1], mask.ctypes.data, 8 * mask.shape[2]
        )
        if result < 0:
            raise ValueError("Mask and helix disagree")
        return result


def masks(cache):
    """Read only the original survey blocks. Never download missing inputs."""
    inputs = blocks(MANIFEST)
    # Round the same float32 positions that TIFXYZ readers will see.
    lookup = lattice(coordinates=np.float32)
    out = np.empty((3, HEIGHT, GRID.angles, RADII // 8), np.uint8)
    rows = SIDE // GRID.dz
    for j, z in enumerate(range(FIRST, STOP)):
        raw = slab(z, lookup, inputs, cache, False)
        window = slice(j * rows, (j + 1) * rows)
        out[0, window] = raw[::2, ::2]
        out[1, window] = raw[::2, 1::2]
        out[2, window] = raw[1::2, ::2]
    return out


def guard(data, owner, mask):
    """Check each new or cross-chart edge halfway along its sampling axis."""
    bad = np.zeros(data.shape, bool)
    angles = mask.shape[2]
    for axis in (0, 1):
        ids = owner.swapaxes(0, axis)
        r = data.swapaxes(0, axis)
        remove = bad.swapaxes(0, axis)
        both = (r[1:] > 0) & (r[:-1] > 0)
        i, j = np.nonzero(both & ((ids[1:] != ids[:-1]) | (ids[:-1] == 0)))
        z, theta = (i, j) if axis == 0 else (j, i)
        mid = np.rint((r[i, j] + r[i + 1, j]) * 0.5).astype(int)
        found = np.zeros(len(mid), bool)
        for shift in (-1, 0, 1):
            radius = (mid + shift).clip(0, mask.shape[-1] * 8 - 1)
            byte = mask[2 - axis, z, theta % angles, radius // 8]
            found |= (byte & (128 >> (radius % 8))) != 0
        remove[i[~found], j[~found]] = True
        remove[i[~found] + 1, j[~found]] = True
    data[bad] = 0
    owner[bad] = 0
    return int(bad.sum())


def raster(items, turns, side):
    """Larger charts have priority where multiple patches claim a cell."""
    n = int(turns.max()) + 1
    if not 1 <= n <= 128 or len(items) > 65535:
        raise ValueError("Unexpected stack size")
    r = np.zeros((n, HEIGHT, GRID.angles), np.float32)
    owner = np.zeros_like(r, dtype=np.uint16)
    for i in sorted(
        range(len(items)), key=lambda i: np.count_nonzero(items[i][2].radius)
    ):
        p = items[i][2]
        y, x = np.nonzero(p.radius)
        z = y + p.row
        theta = x + p.column
        t = turns[i, z // side, theta // side]
        ok = t >= 0
        index = (t[ok], z[ok], theta[ok])
        r[index] = p.radius[y[ok], x[ok]] / 8
        owner[index] = i + 1
    return r, owner


def flat(stack):
    return np.ascontiguousarray(stack.transpose(1, 0, 2)).reshape(stack.shape[1], -1)


def prune(r, owner):
    """Remove endpoints of steep steps and cross-chart tangent failures."""
    remove = np.zeros(r.shape, bool)
    for axis in (0, 1):
        a = r.swapaxes(0, axis)
        ids = owner.swapaxes(0, axis)
        cut = remove.swapaxes(0, axis)
        step = np.diff(a, axis=0)
        valid = (a[1:] > 0) & (a[:-1] > 0)
        seam = ids[:-1] != ids[1:]
        bad = valid & ((abs(step) > 18) | (seam & (abs(step) > 12)))
        bend = (abs(np.diff(step, axis=0)) > 4) & valid[1:] & valid[:-1]
        bad[1:] |= bend & seam[1:]
        bad[:-1] |= bend & seam[:-1]
        cut[1:] |= bad
        cut[:-1] |= bad
    r[remove] = 0
    owner[r == 0] = 0


def spool(items, kernel, side=24):
    if not items or any(
        g != GRID or p.row + len(p.radius) > HEIGHT for g, _, p in items
    ):
        raise ValueError("Use the native PHerc0139 survey")
    turns = assign(items, side)
    stack, labels = raster(items, turns, side)
    dropped = kernel.order(stack)
    r = flat(stack)
    ids = flat(labels)
    del stack, labels
    prune(r, ids)
    print(
        f"{np.count_nonzero(turns >= 0)} tiles, {dropped} radial conflicts, "
        f"{np.count_nonzero(r)} retained vertices",
        flush=True,
    )
    return r, ids


def measure(p):
    """One shared boundary row between batches. Count every quad exactly once."""
    total = 0.0
    for y in range(0, len(p.radius) - 1, 32):
        part = Patch(p.row + y, p.column, p.radius[y : y + 33])
        total += area_cm2(part.xyz(GRID), GRID.voxel_um)
    return total


def pieces(r):
    out = []
    for y, x, v in connected(np.where(r > 0, r, np.nan)):
        p = Patch(y, x, np.rint(v * 8).astype("<u2"))
        if np.count_nonzero(p.radius) < 512:
            continue
        area = measure(p)
        if area >= 0.3:
            if p.radius.size > 16_000_000:
                raise ValueError("Strip exceeds archive limits")
            out.append((p, area))
    return sorted(out, key=lambda pair: -pair[1])


def sources(p, ids):
    h, w = p.radius.shape
    return np.where(p.radius > 0, ids[p.row : p.row + h, p.column : p.column + w], 0)


def summary(patches, ids):
    for i, (p, cm2) in enumerate(patches):
        source = sources(p, ids)
        count = int(np.count_nonzero(p.radius))
        yield {
            "strip": i,
            "cm2": cm2,
            "vertices": count,
            "charts": len(np.unique(source[source > 0])),
            "mask": count - int(np.count_nonzero(source)),
            "row": p.row,
            "column": p.column,
            "height": len(source),
            "width": source.shape[1],
            "turns": source.shape[1] / GRID.angles,
        }


def run(archive, cache, library, out, export=2):
    kernel = Kernel(library)
    r, ids = spool(list(sheets(archive)), kernel)
    initial = list(summary(pieces(r), ids))
    print("Charts only", initial[0], flush=True)
    mask = masks(cache)
    added = kernel.complete(r, mask[0])
    removed = guard(r, ids, mask)
    del mask
    print(f"{added} candidates, {removed} endpoints removed", flush=True)
    patches = pieces(r)
    del r
    rows = list(summary(patches, ids))
    print("After mask support", rows[0], flush=True)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "initial.csv", initial)
    table(out / "strips.csv", rows)
    info = {
        **credit(),
        "changes": "Assigned native M7 charts to turns, filtered intersections and revisited supported holes.",
    }
    save(out / "strips.zip", GRID, patches, info, multi_turn=True)
    np.savez_compressed(
        out / "source.npz",
        **{str(i): sources(p, ids) for i, (p, _) in enumerate(patches)},
    )
    for i, (p, _) in enumerate(patches[:export]):
        write_mesh(out / f"helix-{i:02}.tifxyz", p.xyz(GRID), scale=1 / GRID.dz)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    cli.add_argument("--export", type=int, default=2)
    args = cli.parse_args()
    run(args.archive, args.cache, args.library, args.output, args.export)
