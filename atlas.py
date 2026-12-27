"""Build a strip index directly from the MIT licensed ATLAS-15k grids."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

VERSION = "fabd0c5496d5584a5f4c5783ee60d471198e182f"
TEST = {
    "PHerc0125",
    "PHerc0175A",
    "PHerc0358",
    "PHerc0483A",
    "PHerc0800",
    "PHerc0846B",
    "PHerc1203",
    "PHerc1545",
}
DEV = {"PHerc0139", "PHerc0813", "PHerc1447"}
HEIGHT, WIDTH = 48, 112


def split(scroll):
    if scroll in TEST:
        return "test"
    return "val" if scroll in DEV else "train"


def window(valid):
    """Closest fully supported window to grid centre, determined before looking at CT."""
    h, w = valid.shape
    if h < HEIGHT or w < WIDTH:
        return
    y, x = (h - HEIGHT) // 2, (w - WIDTH) // 2
    if valid[y : y + HEIGHT, x : x + WIDTH].all():
        return y, x
    count = np.pad(~valid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = (
        count[HEIGHT:, WIDTH:]
        - count[HEIGHT:, :-WIDTH]
        - count[:-HEIGHT, WIDTH:]
        + count[:-HEIGHT, :-WIDTH]
    )
    yy, xx = np.where(sums == 0)
    if yy.size:
        i = np.argmin((yy - y) ** 2 + (xx - x) ** 2)
        return int(yy[i]), int(xx[i])


def grid(table, col, i):
    rows = table[col][i].values
    return rows.flatten().to_numpy().reshape(len(rows), -1)


def extract(file, out):
    records = []
    file = pq.ParquetFile(file)
    for batch in file.iter_batches(batch_size=64):
        rows = batch.select(
            ["id", "scroll", "scan", "voxel_um", "3DINK_PRIZE_ALLOWED"]
        ).to_pylist()
        for i, row in enumerate(rows):
            if not row.pop("3DINK_PRIZE_ALLOWED"):
                continue
            key = row["id"]
            score = hashlib.sha256(key.encode()).hexdigest()
            vertical = int(score[-1], 16) % 2
            x = grid(batch, "x", i)
            pos = window((x.T if vertical else x) >= 0)
            if not pos:
                continue
            y0, x0 = pos

            def cut(channel, vertical=vertical, y0=y0, x0=x0):
                view = channel.T if vertical else channel
                return view[y0 : y0 + HEIGHT, x0 : x0 + WIDTH]

            xyz = np.stack(
                [cut(x), cut(grid(batch, "y", i)), cut(grid(batch, "z", i))], -1
            )
            assert np.isfinite(xyz).all() and (xyz >= 0).all()
            row.update(
                rank=score, axis=vertical, y=y0, x=x0, split=split(row["scroll"])
            )
            np.save(out / (key + ".npy"), xyz)
            records.append(row)
    print("extracted", len(records), flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(a.input.glob("*.parquet")):
        index = a.output / (path.stem + ".json")
        if index.exists():
            continue
        entries = extract(path, a.output)
        tmp = index.with_suffix(".part")
        tmp.write_text(json.dumps(entries))
        tmp.replace(index)


if __name__ == "__main__":
    main()
