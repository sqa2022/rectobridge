"""Build a portable comparison of CT textures, individual layers and ink scores."""

import argparse
import base64
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tifffile
from PIL import Image

from mates import table
from slab import STEP, sheets
from survey import ROOT

OFFSETS = [-8, -4, 0, 4, 8]
CREDIT = """CT scans of Herculaneum Papyri. Giorgio Angelotti, Stephen Parsons,
Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau,
Alessandro Mirone et al. (2026). https://github.com/ScrollPrize/open-data
Cropped, traced and resampled on local grids at unit normal offsets.
Ink estimates by Domenico Russo's Reader V5 https://github.com/DomRusso2/reader-v5
Derived data under CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/
Each report identifies the source, coordinate system and orientation scores.
The 16-bit PNG contains Reader scores scaled by 65535. Use support.png to
distinguish unknown sites from zero scores. texture.png is unscaled.
Lattice step is eight native voxels. TIFXYZ directories use XYZ.
"""


def encode(arr):
    stream = io.BytesIO()
    Image.fromarray(arr).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def review(folder, r):
    with Image.open(folder / "support.png") as f:
        keep = np.asarray(f) > 0
    with Image.open(folder / "ink.png") as f:
        ink = np.asarray(f)
    v = tifffile.imread(folder / "profiles.tif")
    if (
        v.shape != (21, *keep.shape)
        or ink.shape != keep.shape
        or keep.sum() != r["pixels"]
    ):
        raise ValueError("Profile dimensions or support count changed")
    if (ink[~keep] != 0).any() or not np.array_equal(keep, (v > 0).sum(0) >= 20):
        raise ValueError("Inconsistent ink mask")
    grid = folder / "surface.tifxyz"
    origin, _, s = next(
        item
        for i, item in enumerate(sheets(folder / "surfaces.zip"))
        if i == r["sheet"]
    )
    xyz = np.stack([tifffile.imread(grid / f"{c}.tif") for c in "xyz"], -1)
    if not np.array_equal(xyz, s.xyz(origin)) or list(origin) != r["origin_zyx"]:
        raise ValueError("Surface changed")
    if tuple((np.array(s.depth.shape) - 1) * STEP + 1) != ink.shape:
        raise ValueError("Unexpected pitch")
    # Exact probability bytes and support survive the browser's PNG decoder.
    rgb = np.stack((ink >> 8, ink & 255, 255 * keep), -1).astype("u1")
    first = int(np.flatnonzero(keep)[len(ink[keep]) // 2])
    contrast = [np.percentile(v[10 + t][keep], [1, 99]).tolist() for t in OFFSETS]
    return dict(
        **r,
        layers=[encode(v[t + 10]) for t in OFFSETS],
        scores=encode(rgb),
        focus=first,
        contrast=contrast,
        axisOrigin=[s.column * STEP, s.row * STEP],
        depth=(s.depth * 4).astype(int).tolist(),
    )


def build(source, out):
    out.mkdir(parents=True, exist_ok=False)
    with (ROOT / "survey-results.csv").open() as f:
        regions = {r["scroll"]: r for r in csv.DictReader(f)}
    entries = []
    stats = []
    paths = sorted(source.glob("*/report.json"))
    if not paths:
        raise ValueError("No CT results")
    with ZipFile(out / "direct-samples.zip", "x", compression=ZIP_DEFLATED) as z:
        z.writestr("README.txt", CREDIT)
        for path in paths:
            r = json.loads(path.read_bytes())
            name = r["scroll"]
            if not re.fullmatch("PHerc[0-9]{4}[AB]?", name) or name != path.parent.name:
                raise ValueError("Expected a named scan")
            for k in ("shape", "origin_zyx"):
                for axis, t in zip("zyx", r[k], strict=True):
                    r[k + "_" + axis] = t
            stats.append(
                {k: v for k, v in r.items() if k not in ("shape", "origin_zyx")}
            )
            if r["sheet"] is None:
                continue
            entries.append(dict(**review(path.parent, r), survey=regions.get(name)))
            for file in (
                "report.json",
                "texture.png",
                "support.png",
                "ink.png",
                "surface.tifxyz/meta.json",
                *(f"surface.tifxyz/{a}.tif" for a in "xyz"),
            ):
                z.write(path.parent / file, f"{name}/{file}")
    table(out / "direct-results.csv", stats)
    if not entries:
        raise ValueError("No complete profiles")
    template = Path(__file__).with_name("direct_view.html").read_text(encoding="utf8")
    payload = json.dumps(
        {"rows": entries, "offsets": OFFSETS}, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (out / "direct.html").write_text(
        template.replace("@@DATA@@", payload), encoding="utf8"
    )
    print(
        len(entries),
        "profile sets",
        sum(t["pixels"] for t in entries),
        "supported pixels",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    build(args.source, args.out)
