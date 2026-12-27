"""Compare the median and highest-error fitted patches at matched physical coordinates."""

import argparse
import base64
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plates import font


def image(blob):
    return Image.open(io.BytesIO(base64.b64decode(blob))).convert("RGB")


def compare(folder, table, out):
    with table.open() as f:
        rows = sorted(
            [r for r in csv.DictReader(f) if r["method"] == "drape"],
            key=lambda x: float(x["distance"]),
        )
    page = Image.new("RGB", (1416, 1166), "white")
    pen = ImageDraw.Draw(page)
    pen.text((22, 16), "Tracing papyrus from 49 points", font=font(35), fill="black")
    pen.text(
        (22, 72),
        "PHerc0800   /   identical grid and XY section within each row   /   37,200 withheld positions per patch",
        font=font(21),
        fill="black",
    )
    for j, label in enumerate(
        ["Bicubic interpolation", "RectoBridge", "Withheld mesh"]
    ):
        pen.text((22 + j * 464, 116), label, font=font(25), fill="black")
    for i, row in enumerate([rows[len(rows) // 2], rows[-1]]):
        y = 165 + i * 487
        raw = (folder / (row["id"] + ".html")).read_text(encoding="utf-8")
        data = json.JSONDecoder().raw_decode(raw.split("const data=", 1)[1])[0]
        shapes = {
            m: np.frombuffer(
                gzip.decompress(base64.b64decode(s["mesh"])), "<f4"
            ).reshape(193, 193, 3)
            for m, s in data["surfaces"].items()
        }
        diff = np.linalg.norm(shapes["spline"] - shapes["drape"], axis=2)
        # Choose the stored XY view nearest the median disagreement.
        scores = np.array([diff[r, c] for r, c in data["sites"]])
        which = int(np.argsort(scores)[len(scores) // 2])
        x, y0, z = data["centres"][which]
        base = image(data["xy"][which]).resize((212, 212), Image.Resampling.BICUBIC)
        label = (
            ["Median", "Highest error"][i]
            + "   /   "
            + row["id"]
            + "   /   z = "
            + str(z)
        )
        pen.text((22, y), label, font=font(20), fill="black")
        for j, (key, grid) in enumerate(shapes.items()):
            pane = data["surfaces"][key]
            pic = image(pane["image"]).resize((420, 420), Image.Resampling.LANCZOS)
            tile = base.copy()
            mark = ImageDraw.Draw(tile)
            covered = np.abs(grid[..., 2] - z) <= 1
            coords = (grid[covered, :2] - [x, y0] + data["half"] + 0.5) * (
                212 / (2 * data["half"])
            )
            for px, py in coords:
                mark.ellipse(
                    (px - 1.75, py - 1.75, px + 1.75, py + 1.75),
                    fill="#72fce1",
                    outline="black",
                    width=1,
                )
            left = 22 + j * 464
            page.paste(pic, (left, y + 35))
            pen.rectangle((left + 222, y + 249, left + 439, y + 467), fill="white")
            page.paste(tile, (left + 225, y + 252))
            if key != "reference":
                pen.rectangle((left, y + 425, left + 204, y + 455), fill="white")
                pen.text(
                    (left + 3, y + 429),
                    f"{pane['error'][0]:.2f} voxels mean error",
                    font=font(17),
                    fill="black",
                )
    pen.text(
        (22, 1140),
        "Vesuvius Challenge open data  ·  CC BY-NC 4.0     /     ATLAS-15k coordinates  ·  Samir Lerognon",
        font=font(16),
        fill="black",
    )
    page.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    compare(Path("results/lattice"), Path("results/sparse.csv"), args.out)
