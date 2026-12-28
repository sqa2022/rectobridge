"""Index CT review images and all crossing profiles for an offline browser."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from join_angle import ACROSS, CLOSEST, geometry, ranges
from join_report import cutoffs, load_runs
from join_scan import crop, sample
from join_section import CUT, wide_selection
from join_sites import scale, spacing


def strip(vol, lo, points, normal):
    """Equal-width columns for the previous, crossing and next cell."""
    path = np.linspace(points[:-1], points[1:], 24, axis=1, endpoint=False).reshape(
        -1, 3
    )
    probes = path + np.arange(-6, 7)[:, None, None] * normal
    return np.rint(sample(vol, probes, lo)).astype(np.uint8)


def profiles(sites, cache, path):
    scan = str(sites["scan"])
    q, _, normal, _, _ = geometry(sites)
    lo, hi = ranges(sites)
    lines = np.zeros((len(q), 13, 72), np.uint8)
    for i in np.lexsort((lo[:, 1] // 128, lo[:, 2] // 128)):
        if sites["kind"][i] == "join":
            vol = crop(cache, scan, lo[i], hi[i])
            lines[i] = strip(vol, lo[i], q[i], normal[i])
    for left in np.unique(sites["left"][sites["kind"] == "join"]):
        idx = (sites["left"] == left) & (sites["kind"] == "join")
        tile = np.vstack(lines[idx])
        values = tile[tile > 0]
        a, b = np.percentile(values, [1, 99]) if len(values) else (0, 255)
        image = 12 + 230 * (tile.astype(float) - a) / max(b - a, 1)
        pic = np.where(tile, np.clip(image, 12, 242), 0)
        Image.fromarray(pic.astype(np.uint8)).save(path / (left + ".png"))


def finite(x):
    return float(x) if np.isfinite(x) else None


def outline(sites, i):
    left, right = sites["xyz"][i, :, 1:3].mean(axis=0)
    mid = (left + right) / 2
    return np.round(np.stack([left, right, sites["alt"][i]]) - mid + CUT, 3).tolist()


def entries(scan, sites, theta, cut, path):
    paired = set(wide_selection(sites))
    with (path / "s" / f"{scan}-rows.csv").open(newline="") as table:
        lengths = {
            int(i): [float(a), float(b), float(c)]
            for i, a, b, c in list(csv.reader(table))[1:]
        }
    for left in np.unique(sites["left"][sites["kind"] == "join"]):
        ix = np.flatnonzero((sites["left"] == left) & (sites["kind"] == "join"))
        if len(np.unique(sites["right"][ix])) != 1:
            raise ValueError("Unexpected branch")
        centre = ix[sites["view"][ix] > 0].item()
        rows = []
        for i in ix:
            xyz = sites["xyz"][i, :, 1:3]
            mid = (xyz.mean((0, 1)) + 0.5) * scale(scan) - 0.5
            rows.append(
                [
                    int(i),
                    finite(theta[i, ACROSS]),
                    finite(theta[i, CLOSEST]),
                    sites["address"][i].tolist(),
                    sites["closest"][i].tolist(),
                    mid.round(3).tolist(),
                ]
            )
        selected = {}
        required = [path / "profiles" / (left + ".png")]
        for i in ix:
            if i in paired:
                selected[str(i)] = outline(sites, i)
                required.extend(
                    path / "wide" / f"{scan}-{i}-{k}.png"
                    for k in ("join", "near", "cuts")
                )
        required.extend(
            path / "s" / f"{scan}-{centre}-{k}.png" for k in ("depth", "cuts", "row")
        )
        for filename in required:
            if not filename.exists():
                raise FileNotFoundError(filename)
        yield {
            "scan": scan,
            "left": left,
            "right": sites["right"][centre],
            "cut": cut,
            "um": spacing(scan),
            "centre": centre,
            "large": bool(sites["view"][centre] == 2),
            "wide": selected,
            "outline": outline(sites, centre),
            "rows": rows,
            "lengths": lengths[centre],
        }


def build(root, cache, out, *, reuse=False):
    runs = load_runs(root)
    thresholds = cutoffs(runs)
    data = []
    path = out / "profiles"
    path.mkdir(parents=True, exist_ok=True)
    for scan, (s, t) in runs.items():
        if not reuse:
            profiles(s, cache, path)
        data.extend(entries(scan, s, t, thresholds[scan], out))
    (out / "review.js").write_text(
        "window.ctReview="
        + json.dumps(data, allow_nan=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    for suffix in (".html", ".js"):
        shutil.copyfile(Path(__file__).with_suffix(suffix), out / ("index" + suffix))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.root, a.cache, a.out)
