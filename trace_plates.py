"""Matched CT and exact error maps for the seven public example cases."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw
from scipy.ndimage import find_objects, map_coordinates

from head_to_head import cases, source
from plates import font
from repair import read_mesh
from review import contrast
from scan import Tiles

LABELS = [
    "1.9 mm extension",
    "1.9 mm hole",
    "3.8 mm extension",
    "Same area + side",
    "Beside the edge",
    "2.3 mm hole",
    "1.8 mm hole",
]
COLORS = ["#195e65", "#f3c768", "#c23a29", "#302942"]
INK = "#12232b"


def read_ct(volume, world):
    """Trilinear interpolation in small blocks without loading a bounding cube."""
    result = np.empty(len(world), np.float32)
    for rows, window, xyz in Tiles(volume, [0, 0, 0]).groups(world):
        lo = np.floor(xyz).astype(int)
        image = window.require(lo, lo + 1)
        result[rows] = map_coordinates(image, xyz.T[::-1], order=1, output=np.float32)
    return result


def surface(volume, mesh, area):
    # 5 samples per grid interval. Interpolate only inside complete quads.
    y, x = np.indices((np.array(area.shape) - 1) * 5 + 1, dtype=np.float32) / 5
    valid = map_coordinates(area.astype("f4"), [y, x], order=1) > 0.9999
    points = np.stack(
        [
            map_coordinates(m, [y[valid], x[valid]], order=1)
            for m in mesh.transpose(2, 0, 1)
        ],
        -1,
    )
    return valid, read_ct(volume, points)


def error_rgb(k, s, errors, spacing):
    e = np.abs(errors["error"])
    covered = errors["covered"]
    rgb = np.full(k.shape + (3,), 255, np.uint8)
    rgb[k] = [214, 220, 219]
    for color, zone in zip(
        COLORS,
        (e <= 2, (e > 2) & (e < spacing / 2), e >= spacing / 2, ~covered),
        strict=True,
    ):
        rgb[s & zone] = ImageColor.getrgb(color)
    return rgb


def paste(out, im, left, top, w, h, smooth=False):
    ratio = min(w / im.width, h / im.height)
    width, height = round(im.width * ratio), round(im.height * ratio)
    scaled = im.resize(
        (width, height),
        Image.Resampling.LANCZOS if smooth else Image.Resampling.NEAREST,
    )
    out.paste(scaled, (left + (w - width) // 2, top + (h - height) // 2))


def draw(root, work, cache, output):
    with (work / "scores.csv").open() as f:
        scores = {r["case"]: r for r in csv.DictReader(f)}
    canvas = Image.new("RGB", (1360, 1640), "white")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, words, sz=20, fill=INK):
        pen.text((x, y), words, font=font(sz), fill=fill, anchor="lt")

    text(30, 25, "Following a buried sheet from its traced edge", 38)
    text(30, 85, "Grey = supplied mesh", 18)
    for x, color, label in zip(
        (310, 530, 766, 1060),
        COLORS,
        ("Within 2 voxels", "Partial credit", "Beyond tolerance", "No coverage"),
        strict=True,
    ):
        pen.rectangle((x, 83, x + 22, 105), fill=color)
        text(x + 30, 86, label, 18)
    for x, label in zip(
        (30, 285, 513, 736, 955, 1150),
        (
            "Area",
            "CT on trace",
            "CT on reference",
            "Error map",
            "Score / 100",
            "Zero credit",
        ),
        strict=True,
    ):
        text(x, 140, label, 21)
    for i, (folder, name) in enumerate(cases(root)):
        top = 177 + i * 199
        pen.line((30, top, 1328, top), fill="#b8c5c6", width=1)
        target = work / folder.name
        case = json.loads((folder / "case.json").read_bytes())
        row = scores[case["name"]]
        mesh, _ = read_mesh(target / "trace.tifxyz", native=False)
        with np.load(folder / "arrays.npz") as d:
            k, s, g = d["K"], d["S"], d["P"]
        with np.load(target / "errors.npz") as errors:
            rgb = error_rgb(k, s, errors, float(row["spacing"]))
        roi = find_objects(s.astype(np.uint8))[0]
        context = tuple(slice(max(0, t.start - 7), t.stop + 7) for t in roi)
        scan = source(name, cache)
        valid, left = surface(scan, mesh[roi], s[roi])
        _, right = surface(scan, g[roi], s[roi])
        for x, values in zip(
            [253, 478], contrast(np.stack((left, right))), strict=True
        ):
            tile = np.full(valid.shape, 255, np.uint8)
            tile[valid] = values
            paste(canvas, Image.fromarray(tile), x, top + 11, 210, 177, True)
        paste(canvas, Image.fromarray(rgb[context]), 703, top + 11, 210, 177)
        text(30, top + 45, name, 19)
        text(30, top + 85, LABELS[i], 22)
        text(30, top + 125, f"{int(row['cells']):,} cells", 17)
        text(958, top + 49, f"{float(row['score']) * 100:.2f}", 31)
        text(958, top + 103, f"prior best  {float(row['best']) * 100:.2f}", 17)
        text(1152, top + 49, f"{float(row['wrong_sheet']) * 100:.2f}%", 28)
        text(
            1152, top + 103, f"{100 * (1 - float(row['coverage'])):.2f}% uncovered", 17
        )
    text(
        30,
        1585,
        "Same grid crop and contrast in each pair. Zero credit includes missed cells and offsets of at least half a winding.",
        18,
    )
    text(
        30,
        1612,
        "Vesuvius Challenge CT  /  CC BY-NC 4.0        ·        RectoLocalScrollSolvers examples        ·        RectoBridge",
        16,
    )
    canvas.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "work", "cache", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    draw(a.root, a.work, a.cache, a.output)
