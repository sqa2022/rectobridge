"""Assemble unordered native VOLUTA turns. Use release numbers only for scoring."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from join_ply import chart, check_strip, nodes, write_strip
from rim import SCROLLS
from selvage import links, margin, paths


def save_csv(file, rows):
    with file.open("x", newline="") as f:
        dst = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        dst.writeheader()
        dst.writerows(rows)


def inspect_maps(root, names, step):
    ends, starts = [], []
    crop_ends, crop_starts = [], []
    sizes = []
    for name in names:
        xyz, mark, sheet = chart(root, name)
        sizes.append((int(nodes(sheet).sum()), int(sheet.sum())))
        for target, side, inset in [
            (ends, 1, 0),
            (starts, -1, 0),
            (crop_ends, 1, 1),
            (crop_starts, -1, 1),
        ]:
            target.append(margin(xyz, mark == 1, sheet, step, side, inset))
    return ends, starts, crop_ends, crop_starts, sizes


def proximity(ends, starts):
    """Baseline using the same marks, row budget and span, distance only."""
    from selvage import concatenate

    a, x = concatenate(ends)
    b, y = concatenate(starts)
    hits = cKDTree(a.mid).sparse_distance_matrix(
        cKDTree(b.mid), 1.9, output_type="coo_matrix"
    )
    i, j = hits.row, hits.col
    n = len(ends)
    p = x[i] * n + y[j]
    idx = np.argsort(p)
    keys, offset, counts = np.unique(p[idx], return_index=True, return_counts=True)
    for key, first, count in zip(keys, offset, counts, strict=True):
        u, v = divmod(int(key), n)
        if u != v and count >= 8:
            z = idx[first : first + count]
            if all(
                len(np.unique(w)) >= 8 and np.ptp(w) >= 15
                for w in (a.row[i[z]], b.row[j[z]])
            ):
                yield u, v


def experiments(ends, starts, crop_ends, crop_starts):
    trial = list(links(ends, starts))
    runs = list(paths(trial))
    edges = {
        "distance": list(proximity(ends, starts)),
        "surface": [(s.src, s.dst) for s in trial],
        "assembled": [(s.src, s.dst) for run in runs for s in run],
    }
    for label, e, b in [
        ("crop_left", crop_ends, starts),
        ("crop_right", ends, crop_starts),
        ("crop_both", crop_ends, crop_starts),
    ]:
        edges[label] = [(s.src, s.dst) for run in paths(links(e, b)) for s in run]
    return runs, edges


def score(scroll, turns, edges):
    n = len(turns)
    for method, pairs in edges.items():
        gaps = np.array([turns[i] - turns[j] for i, j in pairs], int)
        yield {
            "scroll": scroll,
            "method": method,
            "ordered_pairs": n * (n - 1),
            "consecutive": n - 1,
            "hits": int((gaps == 1).sum()),
            "other": len(gaps) - int((gaps == 1).sum()),
            "skip_one": int((gaps == 2).sum()),
            "skip_two": int((gaps == 3).sum()),
            "reverse": int((gaps < 0).sum()),
        }


def recipe(scroll, names, sizes, run):
    ids = [run[0].src] + [s.dst for s in run]
    return {
        "scroll": scroll,
        "scan": SCROLLS[scroll][0],
        "sources": [names[i] for i in ids],
        "vertices": [sizes[i][0] for i in ids],
        "faces": [sizes[i][1] for i in ids],
        "bridges": [s.rc.tolist() for s in run],
    }


def assemble(root, scroll, out, seed=2026):
    _scan, _, step, sequence = SCROLLS[scroll]
    turns = np.random.default_rng(seed).permutation(sequence)
    names = [f"{scroll}_t{i:03}" for i in turns]
    ends, starts, lo, hi, sizes = inspect_maps(root, names, step)
    print(scroll, "indexed", len(names), flush=True)
    runs, edges = experiments(ends, starts, lo, hi)
    # Changing input order must not change a single connection or its addresses.
    reverse = list(paths(links(ends[::-1], starts[::-1])))

    def canonical(groups, ids):
        return {(ids[s.src], ids[s.dst]): s.rc.tolist() for run in groups for s in run}

    if canonical(runs, names) != canonical(reverse, names[::-1]):
        raise ValueError("Order-dependent assembly")
    if not runs:
        raise ValueError("No supported strips")
    out.mkdir(parents=True, exist_ok=False)
    registered = list(score(scroll, turns, edges))
    save_csv(out / "controls.csv", registered)
    print(registered[2], flush=True)
    seams = []
    inventory = []
    for run in sorted(runs, key=lambda row: -len(row)):
        doc = recipe(scroll, names, sizes, run)
        maps = doc["sources"]
        name = maps[0] + "-" + maps[-1].split("_")[1]
        file = out / (name + ".json")
        file.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        stored = json.loads(file.read_text())
        mesh = out / (name + ".ply")
        write_strip(root, stored, mesh)
        nv, nf = check_strip(root, stored, mesh)
        count = sum(len(s.rc) for s in run)
        inventory.append(
            {
                "scroll": scroll,
                "strip": name,
                "maps": len(maps),
                "vertices": nv,
                "faces": nf,
                "bridges": count,
                "bytes": mesh.stat().st_size,
            }
        )
        for s in run:
            seams.append(
                {
                    "scroll": scroll,
                    "strip": name,
                    "left": names[s.src],
                    "right": names[s.dst],
                    "bridges": len(s.rc),
                    "left_span": int(np.ptp(s.rc[:, 0])) + 1,
                    "right_span": int(np.ptp(s.rc[:, 2])) + 1,
                    "median_normal_pitch": round(float(np.median(s.normal_error)), 6),
                    "max_normal_pitch": round(float(np.max(s.normal_error)), 6),
                }
            )
        print("verified", name, len(maps), nv, count, flush=True)
    save_csv(out / "strips.csv", inventory)
    save_csv(out / "seams.csv", seams)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("scroll", choices=SCROLLS)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    assemble(args.sources, args.scroll, args.output, args.seed)
