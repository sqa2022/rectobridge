"""Whole-height, unseeded multi-turn ribbons. Retain only observed mask charts."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numcodecs import blosc

from helix import Kernel, flat, prune
from mates import table
from radial import Patch, area_cm2, connected, save, sheets


def raster(items, order, lo, hi, n):
    """One slot per (turn, height, angle). The larger chart has precedence."""
    angles = items[0][0].angles
    radii = np.zeros((hi - lo, n * angles), np.uint16)
    owner = np.zeros_like(radii, dtype="u4")
    for j in range(len(items) - 1, -1, -1):
        t = order[j]
        p = items[j][2]
        a, b = max(p.row, lo), min(p.row + len(p.radius), hi)
        if t < 0 or a >= b:
            continue
        start = t * angles + p.column
        block = p.radius[a - p.row : b - p.row]
        where = np.s_[a - lo : b - lo, start : start + block.shape[1]]
        np.copyto(radii[where], block, where=block > 0)
        owner[where][block > 0] = j + 1
    return radii, owner


def assemble(items, order, n, kernel, out, rows=40):
    """Filter ambiguous orders and unsupported bends. Two halo rows suffice for prune()."""
    grid = items[0][0]
    height = max(p.row + len(p.radius) for _, _, p in items)
    if n > 384 or n < 1 or grid.angles * rows * n > 50_000_000:
        raise ValueError("Use fewer rows at a time")
    dropped = 0
    before = 0
    after = 0
    for y in range(0, height, rows):
        lo, hi = max(0, y - 2), min(height, y + rows + 2)
        data, owner = raster(items, order, lo, hi, n)
        v = np.s_[y - lo : min(y + rows, height) - lo]
        before += int(np.count_nonzero(data[v]))
        stack = (
            np.ascontiguousarray(
                data.reshape(hi - lo, n, grid.angles).transpose(1, 0, 2), dtype="f"
            )
            * 0.125
        )
        del data
        kernel.order(stack)
        r = flat(stack)
        del stack
        dropped += int(np.count_nonzero((owner[v] != 0) & (r[v] == 0)))
        prune(r, owner)
        after += int(np.count_nonzero(r[v]))
        layer = np.rint(r[v] * 8).astype("<u2").reshape(-1, n, grid.angles)
        del r, owner
        for t in range(n):
            plane = np.ascontiguousarray(layer[:, t])
            with (out / f"{t}-{y}.bin").open("xb") as f:
                f.write(blosc.compress(plane, b"zstd", 2, shuffle=1))
        if y % (10 * rows) == 0:
            print("ordered", y, height, flush=True)
    return {
        "turns": n,
        "height": height,
        "angles": grid.angles,
        "rows": rows,
        "initial": before,
        "ambiguous": dropped,
        "retained": after,
    }


def panels(folder, report, span=3):
    """Use bounded windows. Adjacent panels share only the column needed for the last face."""
    n, h, w, step = [report[k] for k in ("turns", "height", "angles", "rows")]
    if h * (w * span + 1) > 16_000_000 or span <= 0:
        raise ValueError("Reduce panel span")

    def plane(t, y):
        raw = blosc.decompress((folder / f"{t}-{y}.bin").read_bytes())
        return np.frombuffer(raw, "<u2").reshape(min(step, h - y), w)

    for first in range(0, n, span):
        last = min(n, first + span)
        out = np.empty((h, w * (last - first) + int(last < n)), "u2")
        for y in range(0, h, step):
            for j in range(last - first):
                out[y : y + step, j * w : (j + 1) * w] = plane(first + j, y)
            if last < n:
                out[y : y + step, -1] = plane(last, y)[:, 0]
        yield first * w, out


def measure(grid, p):
    return sum(
        area_cm2(
            Patch(p.row + y, p.column, p.radius[y : y + 65]).xyz(grid), grid.voxel_um
        )
        for y in range(0, len(p.radius) - 1, 64)
    )


def pieces(grid, parts):
    for start, plane in parts:
        for row, col, r in connected(np.where(plane > 0, plane.astype("f"), np.nan)):
            if np.count_nonzero(r) < 128:
                continue
            p = Patch(row, start + col, r.astype("u2"))
            area = measure(grid, p)
            if area >= 0.065:
                yield p, area


def run(scan, lib, dest):
    with (scan / "order.csv").open() as f:
        rows = list(csv.DictReader(f))
    with ZipFile(scan / "linked.zip") as stream:
        source = json.loads(stream.read("index.json"))["source"]
    items = list(sheets(scan / "linked.zip", allow_strips=True))
    g = items[0][0]
    order = [int(r["offset"]) for r in rows]
    if len(items) != len(order) or any(
        int(row["chart"]) != i or int(row["vertices"]) != items[i][1]["vertices"]
        for i, row in enumerate(rows)
    ):
        raise ValueError("Incorrect chart list")
    n = 1 + max(int(r["last"]) for r in rows)
    spool = dest / "spool"
    spool.mkdir(parents=True, exist_ok=False)
    blosc.set_nthreads(1)
    report = assemble(items, order, n, Kernel(lib), spool)
    table(dest / "ordered.csv", [report])
    print(report, flush=True)
    del items
    span = min(4, (16_000_000 // report["height"] - 1) // g.angles)
    source.pop("groups", None)
    source.update(
        report,
        span=span,
        changes="Global order from mask charts with ambiguous and unsupported joins removed",
    )
    result = save(
        dest / "strips.zip",
        g,
        pieces(g, panels(spool, report, span)),
        source,
        multi_turn=True,
    )
    largest = max(result["sheets"], key=lambda item: item["cm2"])
    print("strips", len(result["sheets"]), result["cm2"], largest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scan", "library", "dest"]:
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    run(a.scan, a.library, a.dest)
