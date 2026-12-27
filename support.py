"""Look for nearby observations of proposed nodes in other patches of PHerc0800."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from atlas import grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("edits", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = []
    with args.edits.open() as f:
        rows = list(csv.DictReader(f))
    locations = np.array([[float(row[k]) for k in "xyz"] for row in rows])
    owners = np.array([r["id"] for r in rows])
    tree = cKDTree(locations)
    found = np.full(len(rows), np.inf)
    donor = np.full(len(rows), "", dtype="U64")
    for path in sorted(args.shards.glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        if "PHerc0800" not in parquet.read(columns=["scroll"])["scroll"].to_pylist():
            continue
        for batch in parquet.iter_batches(batch_size=64):
            meta = batch.select(
                ["id", "scroll", "box_min_xyz", "box_max_xyz", "3DINK_PRIZE_ALLOWED"]
            ).to_pylist()
            for i, row in enumerate(meta):
                if row["scroll"] != "PHerc0800" or not row["3DINK_PRIZE_ALLOWED"]:
                    continue
                lo, hi = np.array(row["box_min_xyz"]), np.array(row["box_max_xyz"])
                ids = np.asarray(
                    tree.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + 5),
                    dtype=int,
                )
                ids = ids[owners[ids] != row["id"]]
                if not len(ids):
                    continue
                pts = locations[ids]
                ids = ids[np.all((lo - 5 <= pts) & (pts <= hi + 5), axis=1)]
                if not len(ids):
                    continue
                g = np.stack([grid(batch, c, i) for c in "xyz"], axis=-1)
                d, _ = cKDTree(g[g[..., 0] >= 0]).query(locations[ids], distance_upper_bound=5)
                better = d < found[ids]
                found[ids[better]] = d[better]
                donor[ids[better]] = row["id"]
    print("within 5", np.isfinite(found).sum(), "within 2", (found <= 2).sum(), "of", len(rows))
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "row", "col", "other_patch", "distance"])
        for i in np.where(np.isfinite(found))[0]:
            row = rows[i]
            w.writerow([row["id"], row["row"], row["col"], donor[i], round(found[i], 5)])


if __name__ == "__main__":
    main()
