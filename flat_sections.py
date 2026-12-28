"""Locate the same point on an unfolded texture, native XY slice and three meshes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from leaf_book import grey, jpeg
from stitch_ct import Raw
from turn_render import section
from turn_test import reference


class StudyRaw(Raw):
    def __init__(self, cache):
        super().__init__(cache, cache)
        manifest = Path(__file__).with_name("results") / "unroll-ct.txt"
        self.allowed = {
            Path(line.split()[2]).name for line in manifest.read_text().splitlines()
        }

    def tile(self, z, y, x):
        if f"{z // 128}_{y}_{x}" not in self.allowed:
            raise KeyError((z, y, x))
        return super().tile(z, y, x)


def locate(xyz, target, raw, radius):
    """Find a nearby covered CT window. Surface errors never enter the choice."""
    h, w = xyz.shape[:2]
    offsets = sorted(
        (i * i + j * j, i, j) for i in range(-96, 97, 8) for j in range(-96, 97, 8)
    )
    for _, i, j in offsets:
        row, col = target[0] + i, target[1] + j
        if not (0 <= row < h and 0 <= col < w and xyz[row, col, 2] > 0):
            continue
        point = np.rint(xyz[row, col]).astype(int)
        origin = point[:2] - radius
        plane = raw.plane(point[2], origin, point[:2] + radius + 1)
        if np.isfinite(plane).all():
            return row, col, point, origin, plane
    raise ValueError(f"No complete cross-section near {target}")


def traces(mesh, centre, origin, radius):
    """Slice near the cursor and clip to the viewport in the viewer."""
    x, y, z = centre
    hit = np.where(
        (abs(mesh[..., 2] - z) < 32)
        & (abs(mesh[..., 0] - x) < radius + 32)
        & (abs(mesh[..., 1] - y) < radius + 32)
        & (mesh[..., 2] > 0)
    )
    if not len(hit[0]):
        return []
    area = mesh[tuple(slice(max(0, axis.min() - 1), axis.max() + 2) for axis in hit)]
    lines = section(area, z, origin)
    keep = ((lines.max(axis=1) >= 0) & (lines.min(axis=1) <= radius * 2)).all(1)
    return lines[keep].tolist()


def frames(xyz, before, after, raw, radius=64, *, flip=False):
    h, w = xyz.shape[:2]
    # Mirror only the display coordinates. Keep the mesh triangulation intact.
    for k in (3, 2, 1) if flip and w >= h else (1, 2, 3):
        target = (k * h // 4, w // 2) if h > w else (h // 2, k * w // 4)
        row, col, point, origin, plane = locate(xyz, target, raw, radius)
        yield {
            "pixel": [w - 1 - col if flip else col, row],
            "xyz": point.tolist(),
            "image": jpeg(grey(plane, ink=False), 96),
            "paths": [traces(q, point, origin, radius) for q in (xyz, before, after)],
        }


def build(root, adjusted, cache, out, studies):
    raw = StudyRaw(cache)
    sections = {}
    for letter, crops, comparison in studies:
        with (comparison / "comparison.csv").open() as f:
            for row in csv.DictReader(f):
                turn = int(row["turn"])
                name = f"PHerc0139_t{turn:03}"
                filename = row["crop"] + ".npz"
                with (
                    np.load(crops / filename) as data,
                    np.load(comparison / filename) as alignment,
                ):
                    views = list(
                        frames(
                            data["xyz"],
                            reference(root, name),
                            reference(adjusted, name),
                            raw,
                            flip=bool(alignment["flip"]),
                        )
                    )
                key = f"{letter}{turn:03}"
                sections[key] = views
                print(key, [[len(p) for p in v["paths"]] for v in views], flush=True)
    (out / "assets" / "sections.js").write_text(
        "window.sections="
        + json.dumps(sections, allow_nan=False, separators=(",", ":"))
        + ";\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("turns", "adjusted", "cache", "out", "crops", "compare"):
        p.add_argument(arg, type=Path)
    p.add_argument("--long", type=Path, nargs=2)
    a = p.parse_args()
    studies = [("f", a.crops, a.compare)]
    if a.long:
        studies.append(("l", *a.long))
    build(a.turns, a.adjusted, a.cache, a.out, studies)
