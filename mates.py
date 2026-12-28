"""Find repeated surface geometry without mixing scans or reading CT."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from atlas import grid


def records(folder, chosen=None):
    for file in sorted(folder.glob("*.parquet")):
        data = pq.ParquetFile(file)
        if chosen is not None and chosen.isdisjoint(
            data.read(columns=["id"])["id"].to_pylist()
        ):
            continue
        for batch in data.iter_batches(48):
            names = [
                "id",
                "scroll",
                "scan",
                "voxel_um",
                "3DINK_PRIZE_ALLOWED",
                "area_cm2",
            ]
            for i, row in enumerate(batch.select(names).to_pylist()):
                if not row.pop("3DINK_PRIZE_ALLOWED"):
                    continue
                if chosen is None or row["id"] in chosen:
                    yield row, np.stack([grid(batch, k, i) for k in "xyz"], -1)


def samples(surface, stride):
    y, x = np.mgrid[
        2 : surface.shape[0] - 2 : stride, 2 : surface.shape[1] - 2 : stride
    ].reshape(2, -1)
    good = surface[..., 0] >= 0
    keep = (
        good[y, x] & good[y - 2, x] & good[y + 2, x] & good[y, x - 2] & good[y, x + 2]
    )
    y, x = y[keep], x[keep]
    u = surface[y, x + 2] - surface[y, x - 2]
    v = surface[y + 2, x] - surface[y - 2, x]
    n = np.cross(u, v)
    area = np.linalg.norm(n, axis=1)
    ok = (area > 20) & (area < 120)
    return np.column_stack([surface[y, x], n / np.maximum(area[:, None], 0.01), y, x])[
        ok
    ].astype("f4")


def dot(a, b):
    return (a * b).sum(-1)


def shortlist(blocks):
    """Every fifth node. Count contacts with nearly parallel local tangent planes."""
    owner = np.repeat(np.arange(len(blocks)), list(map(len, blocks)))
    values = np.concatenate(blocks)
    p, n = values[:, :3], values[:, 3:6]
    i, j = cKDTree(p).query_pairs(7, output_type="ndarray").T
    other = owner[i] != owner[j]
    i, j = i[other], j[other]
    delta = p[i] - p[j]
    keep = (
        (abs(dot(n[i], n[j])) > 0.93)
        & (abs(dot(n[i], delta)) < 1.8)
        & (abs(dot(n[j], delta)) < 1.8)
    )
    pairs = np.column_stack([owner[i[keep]], owner[j[keep]]])
    keys, counts = np.unique(pairs, return_counts=True, axis=0)
    for (a, b), count in zip(keys, counts, strict=True):
        if count >= 5:
            yield a, b, count


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def find(folder, out):
    found = []
    seen = set()
    for scan, batch in groupby(records(folder), key=lambda pair: pair[0]["scan"]):
        if scan in seen:
            raise ValueError("Expected contiguous shards in ATLAS order")
        seen.add(scan)
        names = []
        blocks = []
        for row, g in batch:
            names.append(row["id"])
            blocks.append(samples(g, 5))
        print(names[0].split("-")[0], len(names), flush=True)
        found.extend(
            {"a": names[i], "b": names[j], "coarse": count}
            for i, j, count in shortlist(blocks)
        )
    table(out, found)


def grids(folder, wanted):
    """A second pass reads the candidate grids only. Yield contacts as both grids arrive."""
    pairs = {}
    for i, pair in enumerate(wanted):
        for key in ("a", "b"):
            pairs.setdefault(pair[key], []).append(i)
    cache = {}
    for row, g in records(folder, set(pairs)):
        name = row["id"]
        cache[name] = (row, g)
        for idx in sorted(pairs[name].copy()):
            pair = wanted[idx]
            a, b = pair["a"], pair["b"]
            if a not in cache or b not in cache:
                continue
            if cache[a][0]["scan"] != cache[b][0]["scan"]:
                raise ValueError("Different scans")
            yield idx, cache[a][0], cache[a][1], cache[b][1]
            for key in a, b:
                pairs[key].remove(idx)
                if not pairs[key]:
                    del cache[key]
    if any(pairs.values()):
        raise ValueError("Incomplete set of patches")


def correspond(a, b):
    """Find targets on a given grid for sampled vertices on b, in row-column units."""
    points = samples(b, 3)
    y, x = np.where(a[..., 0] >= 0)
    distance, nearest = cKDTree(a[y, x]).query(points[:, :3], distance_upper_bound=2.2)
    ok = np.isfinite(distance)
    y, x = y[nearest[ok]], x[nearest[ok]]
    ok2 = (y >= 1) & (x >= 1) & (y < a.shape[0] - 1) & (x < a.shape[1] - 1)
    y, x = y[ok2], x[ok2]
    p = points[ok][ok2]
    valid = (
        (a[y - 1, x, 0] >= 0)
        & (a[y + 1, x, 0] >= 0)
        & (a[y, x + 1, 0] >= 0)
        & (a[y, x - 1, 0] >= 0)
    )
    u = (a[y + 1, x] - a[y - 1, x]) * 0.5
    v = (a[y, x + 1] - a[y, x - 1]) * 0.5
    n = np.cross(u, v)
    den = dot(n, n)
    valid &= (den > 1) & (den < 64) & (abs(dot(n, p[:, 3:6])) > 0.93 * np.sqrt(den))
    delta = p[:, :3] - a[y, x]
    dy = dot(np.cross(delta, v), n) / np.maximum(den, 0.1)
    dx = dot(np.cross(u, delta), n) / np.maximum(den, 0.1)
    err = np.linalg.norm(delta - dy[:, None] * u - dx[:, None] * v, axis=1)
    valid &= (err < 0.7) & (np.maximum(abs(dy), abs(dx)) < 1)
    return np.column_stack([p[:, 6:], y + dy, x + dx, err])[valid].astype("f4")


def matches(folder, pairs, output):
    with pairs.open() as f:
        rows = list(csv.DictReader(f))
    output.mkdir(exist_ok=False)
    for i, row, a, b in grids(folder, rows):
        c = correspond(a, b)
        with (output / f"{i}.npz").open("xb") as f:
            np.savez(
                f,
                xy=c,
                shapes=np.array([a.shape[:2], b.shape[:2]]),
                voxel=row["voxel_um"],
            )
        if i % 50 == 0:
            print(i, rows[i]["a"], len(c), flush=True)


if __name__ == "__main__":
    prog = argparse.ArgumentParser(description=__doc__)
    prog.add_argument("source", type=Path)
    prog.add_argument("pairs", type=Path)
    prog.add_argument("--matches", type=Path)
    args = prog.parse_args()
    if args.matches:
        matches(args.source, args.pairs, args.matches)
    else:
        find(args.source, args.pairs)
