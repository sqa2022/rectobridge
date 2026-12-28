"""Build an offline desk for the highest-priority changes in winding identity."""

import argparse
import base64
import csv
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from height import STEP, brick
from radial_scan import MANIFEST, blocks
from reach import TARGET
from turn_test import reference

HALF = 48
OFFSETS = (-8, 0, 8)


def frame(a, b):
    center = (a + b) / 2
    up = center - [TARGET.cx, TARGET.cy, center[2]]
    right = b - a
    normal = np.cross(right, up)
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("Edge has no radial cross-section")
    normal /= np.linalg.norm(normal)
    up /= np.linalg.norm(up)
    return center, np.stack([np.cross(up, normal), -up, normal])


def intersections(mesh, center, axes):
    """Intersect the complete t2 faces with a plane, keeping the source diagonal."""
    valid = mesh[..., 2] > 0
    faces = valid[1:, 1:] & valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:]
    p = (mesh - center) @ axes.T
    depth = p[..., 2] >= 0
    n = sum(
        depth[i : i + faces.shape[0], j : j + faces.shape[1]].astype(int)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    y, x = np.nonzero(faces & (n > 0) & (n < 4))
    a, b, c, d = p[y, x], p[y + 1, x], p[y + 1, x + 1], p[y, x + 1]
    t = np.vstack((np.stack([a, b, c], 1), np.stack([a, c, d], 1)))
    u = np.roll(t, -1, axis=1)
    cross = (t[..., 2] >= 0) != (u[..., 2] >= 0)
    h, k = t[cross], u[cross]
    ratio = h[:, 2] / (h[:, 2] - k[:, 2])
    lines = (h[:, :2] + ratio[:, None] * (k[:, :2] - h[:, :2])).reshape(-1, 2, 2)
    outside = ((lines.min(1) > HALF) | (lines.max(1) < -HALF)).any(1)
    return lines[~outside].round(3).tolist()


def section(center, axes, folder, manifest):
    y, x = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1]
    world = center + x[..., None] * axes[0] + y[..., None] * axes[1]
    ids, local = divmod(np.rint(world[..., ::-1]).astype(int).reshape(-1, 3), STEP)
    keys, inverse = np.unique(ids, axis=0, return_inverse=True)
    colors = np.full(len(ids), 170, "u1")
    for i, key in enumerate(map(tuple, keys)):
        if key in manifest:
            data = brick(folder, key, manifest[key], False)
            use = inverse == i
            colors[use] = np.where(data[tuple(local[use].T)] > 0, 38, 250)
    buf = io.BytesIO()
    Image.fromarray(colors.reshape(y.shape)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(cases, cache, refs, output):
    manifest = blocks(MANIFEST)

    @lru_cache(maxsize=4)
    def winding(i):
        return reference(refs, f"0139_w{i:03}")

    pages = []
    with cases.open() as f:
        for row in csv.DictReader(f):
            if row["case"] != "apart6":
                continue
            ends = np.array(
                [[float(row[f"{s}_{k}"]) for k in "xyz"] for s in ("old", "new")]
            )
            ids = [int(row[k]) for k in ("old_id", "new_id")]
            center, axes = frame(*ends)
            panels = []
            for offset in OFFSETS:
                at = center + offset * axes[2]
                panels.append(
                    {
                        "offset": offset,
                        "mask": section(at, axes, cache, manifest),
                        "lines": [intersections(winding(i), at, axes) for i in ids],
                    }
                )
            pages.append(
                {
                    "strip": int(row["strip"]),
                    "ends": ends.tolist(),
                    "ids": ids,
                    "points": ((ends - center) @ axes[:2].T).tolist(),
                    "axes": axes.tolist(),
                    "center": center.tolist(),
                    "panels": panels,
                }
            )
    if not pages:
        raise ValueError("No separated cases")
    view = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(
        {"pages": pages, "half": HALF}, separators=(",", ":"), allow_nan=False
    )
    with output.open("x", encoding="utf-8") as f:
        f.write(view.replace("/*SEAMS*/", payload))
    print(len(pages), "edges", sum(len(p["panels"]) for p in pages), "planes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "native", "refs", "output"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    build(a.cases, a.native, a.refs, a.output)
