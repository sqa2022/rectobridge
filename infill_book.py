"""Assemble an offline atlas and a compact plate from matched depth windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from infill_cuts import CENTERS, ROOT
from infill_study import OPEN
from plates import font
from turn_book import encode

TITLES = ("Equal spacing", "Scroll Between", "RectoBridge", "Registered trace")
COLORS = ("#febd65", "#ff9dd0", "#48eadd", "#ffffff")
EXAMPLES = [(43, 45, 1), (47, 51, 2), (52, 55, 2), (25, 29, 1)]


def sections(scratch, scores):
    with scores.open(newline="") as f:
        table = {
            (int(r["lower"]), int(r["upper"]), int(r["slot"]), r["method"]): 100
            * int(r["over8"])
            / int(r["n"])
            for r in csv.DictReader(f)
        }
    for (a, b), (_, _, radius) in CENTERS.items():
        for j in range(1, max(2, b - a)):
            with np.load(scratch / f"{a}-{b}-{j}.npz") as stack:
                tex = stack["textures"]
                cuts = stack["cuts"]
                methods = ["even", "estimate", "infill"]
                stats = [table.get((a, b, j, k)) for k in methods]
                target = None if (a, b) == OPEN else a + j
                lines = [
                    [stack[f"m{i}z{s}"].tolist() for s in range(len(cuts))]
                    for i in range(len(tex))
                ]
                yield (
                    {
                        "a": a,
                        "b": b,
                        "number": j,
                        "target": target,
                        "width": 2 * radius * 20.5 * 9.362 / 1000,
                        "lo": stack["lo"].tolist(),
                        "lines": lines,
                        "rates": stats,
                    },
                    tex,
                    cuts,
                )


def tile(cut, segments, hue):
    out = (
        Image.fromarray(cut)
        .convert("RGB")
        .resize((708, 484), Image.Resampling.BILINEAR)
    )
    draw = ImageDraw.Draw(out)
    for (x, y), (u, v) in segments:
        draw.line([(4 * x + 2, 4 * y + 2), (4 * u + 2, 4 * v + 2)], fill=hue, width=4)
    return out


def plate(examples, path):
    out = Image.new("RGB", (1552, 1780), "white")
    draw = ImageDraw.Draw(out)

    def label(x, y, value, size):
        draw.text((x, y), value, font=font(size), fill="black", anchor="lt")

    label(24, 18, "Which sheet lies between the two traces?", 38)
    label(
        24,
        77,
        "PHerc0139     Surface texture and XY cross-section at the same position     |     Error above 8 voxels on all comparable rays",
        20,
    )
    for i, title in enumerate(TITLES):
        label(216 + 330 * i, 129, title, 23)
    for i, key in enumerate(EXAMPLES):
        entry, tex, cuts = examples[key]
        mid = len(cuts) // 2
        y = 172 + i * 392
        a, b, j = key
        draw.line((24, y, 1514, y), fill="#bbb")
        label(24, y + 15, f"W{a + j:03}", 30)
        label(24, y + 75, f"W{a:03} to W{b:03}", 18)
        label(24, y + 119, f"Slot {j} of {b - a - 1}", 18)
        label(24, y + 164, f"{entry['width']:.2f} mm across", 17)
        label(24, y + 240, f"z = {entry['lo'][2] + mid * 2}", 18)
        label(24, y + 270, "1.66 mm across", 17)
        for n, t in enumerate(tex):
            x = 216 + n * 330
            h = len(t)
            half = round(h * 0.25)
            panel = Image.fromarray(t[h // 2 - half : h // 2 + half, :]).resize(
                (315, 157), Image.Resampling.LANCZOS
            )
            out.paste(panel, (x, y + 14))
            box = tile(cuts[mid], entry["lines"][n][mid], COLORS[n])
            out.paste(
                box.crop((0, 64, 708, 420)).resize(
                    (315, 158), Image.Resampling.LANCZOS
                ),
                (x, y + 180),
            )
            if n < 3:
                label(x, y + 350, f"{entry['rates'][n]:.2f}%", 20)
    label(
        24,
        1746,
        "Texture crops show part of each test region. Percentages refer to the full bracket and indicated slot.",
        18,
    )
    out.save(path)


def build(scratch, scores, out):
    atlas = []
    examples = {}
    for item, tex, cuts in sections(scratch, scores):
        key = item["a"], item["b"], item["number"]
        if key in EXAMPLES:
            examples[key] = (item, tex, cuts)
        # All textures in a window use the same intensity range.
        item["images"] = [encode(t) for t in tex]
        item["cuts"] = [encode(t, "png") for t in cuts]
        atlas.append(item)
    out.mkdir(exist_ok=True, parents=True)
    plate(examples, out / "infill.png")
    template = (ROOT / "infill_view.html").read_text(encoding="utf8")
    data = json.dumps(
        {"names": TITLES, "colors": COLORS, "cases": atlas}, separators=(",", ":")
    )
    (out / "infill.html").write_text(
        template.replace("__WINDOWS__", data), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.scratch, args.table, args.out)
