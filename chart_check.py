"""Check the exported vertices against a held-out family of turn meshes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from brackets import coordinates
from head_to_head import write_table
from repair import read_mesh
from turn_audit import project, reference


def charts(clear, refs):
    import between

    with (clear / "clearance.csv").open() as f:
        entries = list(csv.DictReader(f))
    for e in entries:
        key = int(e["lower"])
        if key < 43 or key > 49 or not int(e["vertices8"]):
            continue
        r = between.bracket(
            *(coordinates(refs / f"0139_w{i:03}") for i in (key, key + 1))
        )
        path = clear / ("clear-" + e["file"])
        g = read_mesh(path, native=False)[0]
        keep = g[..., 2] > 0
        assert not (keep & ~r.mask).any()
        pick = keep[r.mask]
        depth = np.sum((g[keep] - r.origin[pick]) * r.direction[pick], axis=1)
        yield (
            path.name,
            int(e["count"]),
            int(e["slot"]),
            r.origin[pick],
            r.direction[pick],
            r.width[pick],
            depth,
        )


def check(clear, refs, turns, out, flags=None):
    data = list(charts(clear, refs))
    origin, direction, width, z = [
        np.concatenate([row[j] for row in data]) for j in range(3, 7)
    ]
    h, safe = project(origin, direction, turns, range(43, 51))
    ok, strict, n, target = reference(h, safe, width)
    result = []
    if flags:
        flags.mkdir(parents=True, exist_ok=False)
    start = 0
    for name, k, j, *_, depth in data:
        rows = slice(start, start + len(depth))
        a = strict[rows]
        b = a & (n[rows] == k)
        d = np.abs(target[rows, j - 1] - z[rows])
        if flags:
            mark = np.select(
                [a & ~b, b & (d <= 2), b & (d <= 8), b], [1, 2, 3, 4], default=0
            ).astype("u1")
            np.save(flags / (name + ".npy"), mark)
            for i in np.flatnonzero(mark == 4):
                p = i + start
                print(name, i, origin[p] + direction[p] * z[p], "offset", d[i])
        result.append(
            {
                "file": name,
                "vertices": len(depth),
                "eligible": int(ok[rows].sum()),
                "read": int(a.sum()),
                "same_count": int(b.sum()),
                "within2": int((b & (d <= 2)).sum()),
                "over8": int((b & (d > 8)).sum()),
            }
        )
        start += len(depth)
    write_table(out, result)
    for key in list(result[0])[1:]:
        print(key, sum(row[key] for row in result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clear", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("turns", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--flags", type=Path)
    args = p.parse_args()
    check(args.clear, args.refs, args.turns, args.out, args.flags)
