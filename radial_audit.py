"""Two-way geometric checks against the 37 PHerc0139 registrations."""

import argparse
import csv
import ctypes as ct
import time
from pathlib import Path

import numpy as np

from radial import Patch, area_cm2, connected, credit, save, sheets
from turn_test import reference


def xyz(x, ndim):
    x = np.ascontiguousarray(x, dtype="f4")
    if (
        x.ndim != ndim
        or x.shape[-1] != 3
        or x.size > 2**31
        or not np.isfinite(x).all()
        or np.max(np.abs(x), initial=0) > 1e6
    ):
        raise ValueError("Expected finite XYZ coordinates in the scan frame")
    return x


class Distances:
    """Index queries once. Stream target triangles past the same point grid."""

    def __init__(self, library, points, owners=None, limit=8):
        self.lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        ptr, num = ct.c_void_p, ct.c_int
        self.lib.make_index.argtypes = [ptr, ptr, num]
        self.lib.make_index.restype = ptr
        self.lib.free_index.argtypes = [ptr]
        self.lib.free_index.restype = None
        self.lib.update_index.argtypes = [
            ptr,
            ptr,
            num,
            num,
            ct.c_double,
            num,
            ptr,
            ptr,
        ]
        self.lib.update_index.restype = None
        self.points = xyz(points, 2)
        n = len(self.points)
        if n == 0 or not 0 < limit <= 64:
            raise ValueError("No points or invalid radius")
        self.limit = limit
        self.owner = None
        if owners is not None:
            self.owner = np.ascontiguousarray(owners, "i4")
            if self.owner.shape != (n,):
                raise ValueError("One owner per query")
        self.reset()
        self.index = self.lib.make_index(
            self.points.ctypes.data,
            None if self.owner is None else self.owner.ctypes.data,
            n,
        )
        if not self.index:
            raise MemoryError("Could not allocate the vertex grid")

    def reset(self):
        self.d2 = np.full(len(self.points), np.inf)
        self.nearest = np.full(len(self.points), -1, "i4")

    def update(self, mesh, identifier):
        if not self.index or not 0 <= identifier < 2**31:
            raise ValueError("Invalid index or ID")
        g = xyz(mesh, 3)
        self.lib.update_index(
            self.index,
            g.ctypes.data,
            *g.shape[:2],
            self.limit,
            identifier,
            self.d2.ctypes.data,
            self.nearest.ctypes.data,
        )

    def cells(self, mesh, valid):
        """Identify the nearest valid cell independently for each query."""
        g = xyz(mesh, 3)
        mask = np.ascontiguousarray(valid, dtype=np.uint8)
        if (
            not self.index
            or self.owner is not None
            or mask.shape != (g.shape[0] - 1, g.shape[1] - 1)
        ):
            raise ValueError("Invalid grid, face mask or index")
        ptr, num = ct.c_void_p, ct.c_int
        apply = self.lib.update_cells
        apply.argtypes = [ptr, ptr, ptr, num, num, ct.c_double, ptr, ptr]
        apply.restype = None
        self.d2.fill(np.inf)
        self.nearest.fill(-1)
        apply(
            self.index,
            g.ctypes.data,
            mask.ctypes.data,
            *g.shape[:2],
            self.limit,
            self.d2.ctypes.data,
            self.nearest.ctypes.data,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.free_index(self.index)
        self.index = None


def refs(folder):
    for i in range(23, 60):
        yield i, reference(folder, f"0139_w{i:03}")


def charts(path):
    for i, (grid, _, patch) in enumerate(sheets(path)):
        yield i, patch.xyz(grid)


def points(meshes):
    cuts = [0]
    items = []
    for _, xyz in meshes:
        items.append(xyz[xyz[..., 2] > 0])
        cuts.append(cuts[-1] + len(items[-1]))
    return np.concatenate(items), cuts


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coverage(library, folder, archive, out):
    t = time.monotonic()
    queries, cuts = points(refs(folder))
    with Distances(library, queries) as index:
        for j, g in charts(archive):
            index.update(g, j)
            if j % 100 == 0:
                print("Scored", j, round(time.monotonic() - t, 2), flush=True)
    rows = []
    for k, (i, g) in enumerate(refs(folder)):
        d = index.d2[cuts[k] : cuts[k + 1]]
        ids = index.nearest[cuts[k] : cuts[k + 1]]
        counts = np.bincount(ids[d <= 9])
        rows.append(
            {
                "winding": i,
                "cm2": area_cm2(g),
                "vertices": len(d),
                "within3": int((d <= 9).sum()),
                "within6": int((d <= 36).sum()),
                "within8": int((d <= 64).sum()),
                "largest_id": int(counts.argmax()) if counts.size else -1,
                "largest_within3": int(counts.max(initial=0)),
            }
        )
    write(out / "radial-coverage.csv", rows)
    print(
        "Forward",
        len(queries),
        sum(r["within3"] for r in rows) / len(queries),
        sum(r["within6"] for r in rows) / len(queries),
        flush=True,
    )


def subpatches(archive, keep, cuts):
    for j, (grid, _, patch) in enumerate(sheets(archive)):
        r = patch.radius
        ok = r > 0
        ok[ok] = keep[cuts[j] : cuts[j + 1]]
        for dy, dx, part in connected(np.where(ok, r, np.nan)):
            sub = Patch(patch.row + dy, patch.column + dx, part.astype("<u2"))
            area = area_cm2(sub.xyz(grid), grid.voxel_um)
            if area >= 0.3:
                yield j, sub, area


def isolated(archive, keep, cuts, rows):
    for j, sub, area in subpatches(archive, keep, cuts):
        rows.append(
            {
                "id": len(rows),
                "source_sheet": j,
                "row": sub.row,
                "column": sub.column,
                "vertices": int(np.count_nonzero(sub.radius)),
                "cm2": area,
            }
        )
        yield sub, area


def reverse(library, folder, archive, out):
    t = time.monotonic()
    queries, cuts = points(charts(archive))
    n = len(cuts) - 1
    owners = np.repeat(np.arange(n, dtype="i4"), np.diff(cuts))
    with Distances(library, queries, owners) as index:
        for i, g in refs(folder):
            index.update(g, i + n)
        clear = index.d2 > 64
        print(
            "Clear of t2",
            clear.sum(),
            len(queries),
            round(time.monotonic() - t, 1),
            flush=True,
        )
        index.reset()
        for j, g in charts(archive):
            index.update(g, j)
            if j % 100 == 0:
                print("Screened", j, round(time.monotonic() - t, 1), flush=True)
    both = clear & (index.d2 > 64)
    records = []
    for i in range(n):
        sl = slice(cuts[i], cuts[i + 1])
        records.append(
            {
                "id": i,
                "vertices": cuts[i + 1] - cuts[i],
                "t2_clear8": int(clear[sl].sum()),
                "other_sheet_clear8": int((index.d2[sl] > 64).sum()),
                "both_clear8": int(both[sl].sum()),
            }
        )
    write(out / "radial-reverse.csv", records)
    parts = []
    grid, _, _ = next(sheets(archive))
    source = {
        **credit(),
        "parent": archive.name,
        "screen": "Vertices >8 voxels from all 37 t2 meshes and all other radial scan charts",
    }
    meta = save(
        out / "radial-isolated.zip", grid, isolated(archive, both, cuts, parts), source
    )
    if parts:
        write(out / "radial-isolated.csv", parts)
    print(
        "Isolated", len(parts), meta["cm2"], round(time.monotonic() - t, 1), flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("refs", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--library", type=Path, required=True)
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    coverage(a.library, a.refs, a.archive, a.dest)
    reverse(a.library, a.refs, a.archive, a.dest)


if __name__ == "__main__":
    main()
