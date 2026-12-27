"""Build an additive edit set and replay 16 actual hole outlines on held-out grids."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage as ndi

from atlas import grid
from holes import COSTS, apply, build_system, components, proposals
from prepare import index


def native(folder):
    for path in sorted(folder.glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        names = set(parquet.read(columns=["scroll"])["scroll"].to_pylist())
        if "PHerc0800" not in names:
            continue
        for batch in parquet.iter_batches(batch_size=64):
            for i, row in enumerate(
                batch.select(["id", "scroll", "3DINK_PRIZE_ALLOWED"]).to_pylist()
            ):
                if row["scroll"] != "PHerc0800" or not row["3DINK_PRIZE_ALLOWED"]:
                    continue
                x = grid(batch, "x", i)
                if x.min() >= 0:
                    continue
                labels, n = components(x >= 0)
                if n:
                    xyz = np.stack([x, grid(batch, "y", i), grid(batch, "z", i)], -1)
                    yield row["id"], xyz, labels


def edits(folder, out, costs):
    shapes = []
    audit = []
    with (out / "edits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "row", "col", "x", "y", "z"])
        for name, xyz, labels in native(folder):
            result, stats = proposals(xyz, costs)
            assert np.array_equal(result[labels == 0], xyz[labels == 0])
            audit.append(dict(id=name, **stats))
            for y, x in zip(*np.where((labels > 0) & (result[..., 2] > 0)), strict=False):
                writer.writerow([name, y, x, *result[y, x]])
            for k, region in enumerate(ndi.find_objects(labels), 1):
                mask = labels[region] == k
                if mask.shape[0] > mask.shape[1]:
                    mask = mask.T
                h, w = mask.shape
                if h <= 44 and w <= 108:
                    shapes.append((int(mask.sum()), name, k, mask))
    (out / "candidates.json").write_text(json.dumps(audit, indent=1) + "\n")
    print("native", len(audit), {k: sum(r[k] for r in audit) for k in stats}, flush=True)
    return sorted(shapes, key=lambda x: (-x[0], x[1], x[2]))[:16]


def benchmark(out, folder, costs, shapes):
    rows = [r for r in index(folder) if r["split"] == "test"]
    with (out / "replay.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "source", "component", "nodes", "method", "mean_xyz", "within2", "over5"]
        )
        for i, (count, source, k, mask) in enumerate(shapes):
            h, w = mask.shape
            missing = np.zeros((48, 112), bool)
            y, x = (48 - h) // 2, (112 - w) // 2
            missing[y : y + h, x : x + w] = mask
            group = rows[i :: len(shapes)]
            data = np.stack([np.load(folder / (r["id"] + ".npy")) for r in group])
            truth = data[:, missing].copy()
            data[:, missing] = np.nan
            scores = []
            for method in ["harmonic", "biharmonic", "learned"]:
                system = build_system(missing, np.ones_like(missing), costs, method)
                estimates = np.concatenate([apply(system, b) for b in np.array_split(data, 12)])
                distance = np.linalg.norm(estimates - truth, axis=-1)
                scores.append(round(float(distance.mean()), 4))
                for row, d in zip(group, distance, strict=False):
                    writer.writerow(
                        [
                            row["id"],
                            source,
                            k,
                            count,
                            method,
                            d.mean(),
                            (d <= 2).mean(),
                            (d > 5).mean(),
                        ]
                    )
            print(i, count, scores, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("strips", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    costs = np.load(COSTS)
    shapes = edits(a.shards, a.out, costs)
    benchmark(a.out, a.strips, costs, shapes)


if __name__ == "__main__":
    main()
