"""Create a standalone review page or export selected components as TIFXYZ."""

import argparse
import base64
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from corpus import native
from repair import write_mesh


def relief(g, original):
    valid = g[..., 2] > 0
    dy, dx = np.gradient(g, axis=(0, 1))
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    # Per-patch lighting. The original and proposal share the same light.
    sv, su = np.gradient(original, axis=(0, 1))
    ref = np.cross(su, sv)
    axis = np.median(ref[original[..., 2] > 0], axis=0)
    axis /= max(np.linalg.norm(axis), 1e-6)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    v = np.cross(axis, u)
    intensity = np.clip(164 + 160 * n @ (u + 0.6 * v), 28, 235).astype(np.uint8)
    intensity[~valid] = 255
    buf = io.BytesIO()
    Image.fromarray(intensity).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def datasets(shards, folder):
    by_id = defaultdict(list)
    with (folder / "edits.csv").open() as f:
        for r in csv.DictReader(f):
            by_id[r["id"]].append(r)
    with (folder / "support.csv").open() as f:
        near = {
            (r["id"], int(r["row"]), int(r["col"]))
            for r in csv.DictReader(f)
            if float(r["distance"]) <= 2
        }
    for key, grid, labels in native(shards):
        patches = []
        candidate = grid.copy()
        for row in by_id[key]:
            y, x = int(row["row"]), int(row["col"])
            component = int(labels[y, x])
            if component <= 0 or grid[y, x, 0] >= 0:
                raise ValueError(f"Coordinate already populated in {key}")
            candidate[y, x] = [float(row[c]) for c in "xyz"]
            patches.append([x, y, component, int((key, y, x) in near)])
        yield key, grid, labels, candidate, patches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument(
        "--selection",
        type=Path,
        help="Export newly named meshes instead of creating the review page",
    )
    a = p.parse_args()
    if a.target.exists():
        raise FileExistsError(a.target)
    token = hashlib.sha256((a.results / "edits.csv").read_text().encode()).hexdigest()
    selections = None
    if a.selection:
        sel = json.loads(a.selection.read_bytes())
        if sel["digest"] != token:
            raise ValueError("Selection belongs to a different edit set")
        selections = sel["choices"]
    views = []
    for key, grid, labels, candidate, patches in datasets(a.shards, a.results):
        if selections is None:
            views.append(
                {
                    "id": key,
                    "n": int(labels.max()),
                    "before": relief(grid, grid),
                    "after": relief(candidate, grid),
                    "pts": patches,
                }
            )
        elif selections.get(key):
            eligible = {pt[2] for pt in patches}
            if not set(selections[key]) <= eligible:
                raise ValueError("Unrecognized selection")
            chosen = np.isin(labels, selections[key])
            out = grid.copy()
            out[chosen] = candidate[chosen]
            write_mesh(a.target / (key + "-reviewed"), out)
    if selections is None:
        template = Path(__file__).with_name("workbench.html").read_text(encoding="utf-8")
        content = json.dumps({"digest": token, "views": views}, separators=(",", ":"))
        a.target.write_text(template.replace("/*MESHES*/", content), encoding="utf-8")
        print(len(views), "patches", sum(len(v["pts"]) for v in views), "vertices")


if __name__ == "__main__":
    main()
