"""Freeze Join sites and matched distance controls before looking at CT."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from join_ply import chart
from join_roll import proximity
from join_view import panels
from rim import SCROLLS
from selvage import margin

LEVEL = {"PHerc0139": 0, "PHerc1451": 2, "PHerc0332": 2, "PHercParis4": 2}


def scale(scan):
    return 2 ** LEVEL[scan]


def spacing(scan):
    return scale(scan) * SCROLLS[scan][1]


def centres(xyz, scan):
    return (np.asarray(xyz, dtype=float) + 0.5) / scale(scan) - 0.5


def lot(left, right):
    return hashlib.sha256(f"join-ct-v1/{left}/{right}".encode()).digest()


def nearest(a, b):
    """Return closest eligible destination. Resolve exact ties by destination row."""
    dist, ids = cKDTree(b).query(a, k=2)
    idx = ids[:, 0].copy()
    for i in np.flatnonzero(dist[:, 0] == dist[:, 1]):
        idx[i] = np.argmin(np.sum((b - a[i]) ** 2, axis=1))
    return dist[:, 0], idx


def distance_site(a, b, pitch):
    dist, idx = nearest(a.mid, b.mid)
    rows = np.flatnonzero(dist <= 1.9)
    i = rows[len(rows) // 2]
    j = idx[i]
    left, right = a.mid[i], b.mid[j]
    q = np.stack([left - a.along[i], left, right, right + b.along[j]])
    d = np.stack([a.down[i], a.down[i], b.down[j], b.down[j]]) / 2
    return (
        np.stack([q - d, q + d]).astype(float) * pitch,
        [a.row[i], a.col[i], b.row[j], b.col[j]],
    )


def build(root, rolls, scan):
    native, _, pitch, order = SCROLLS[scan]
    names = [f"{scan}_t{i:03}" for i in order]
    end, start = [], []
    for name in names:
        xyz, mark, faces = chart(root, name)
        end.append(margin(xyz, mark == 1, faces, pitch, 1))
        start.append(margin(xyz, mark == 1, faces, pitch, -1))

    edges = {}
    for file in sorted(rolls.glob(scan + "_t*.json")):
        doc = json.loads(file.read_text())
        if doc["scan"] != native:
            raise ValueError("Unexpected registration")
        for e in panels(doc, root, {}):
            key = (e["left"], e["right"])
            if key in edges or e["step"] != pitch:
                raise ValueError("Duplicate edge or mismatched pitch")
            edges[key] = e
    if not edges:
        raise ValueError(f"No strip recipes under {rolls}")
    survey = set(sorted(edges, key=lambda pair: lot(*pair))[:32])
    rows = []
    for (left, right), e in sorted(edges.items()):
        xyz = np.array(e["xyz"]).reshape(-1, 2, 4, 3)
        dest = start[names.index(right)]
        _, chosen = nearest(xyz[:, :, 1].mean(axis=1) / pitch, dest.mid)
        for k, (p, rc, j) in enumerate(zip(xyz, e["rc"], chosen, strict=True)):
            view = (2 if (left, right) in survey else 1) if k == len(xyz) // 2 else 0
            rc2 = (dest.row[j], dest.col[j])
            alt = dest.mid[j] * pitch if list(rc2) != rc[2:] else p[:, 2].mean(0)
            rows.append(("join", left, right, k, view, rc, rc2, p, alt))
    for u, v in sorted(proximity(end, start)):
        p, rc = distance_site(end[u], start[v], pitch)
        kind = "adjacent" if order[u] - order[v] == 1 else "other"
        rows.append((kind, names[u], names[v], 0, 0, rc, rc[2:], p, p[:, 2].mean(0)))
    arrays = {
        k: np.asarray(col)
        for k, col in zip(
            (
                "kind",
                "left",
                "right",
                "index",
                "view",
                "address",
                "closest",
                "xyz",
                "alt",
            ),
            zip(*rows, strict=True),
            strict=True,
        )
    }
    for key in ("xyz", "alt"):
        arrays[key] = centres(arrays[key], scan)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", choices=LEVEL)
    parser.add_argument("maps", type=Path)
    parser.add_argument("rolls", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    data = build(a.maps, a.rolls, a.scan)
    with a.out.open("xb") as f:
        np.savez_compressed(f, scan=a.scan, **data)
    print(a.scan, np.unique(data["kind"], return_counts=True))


if __name__ == "__main__":
    main()
