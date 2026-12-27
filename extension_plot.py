"""Compare per-cell credit in two W059 requests and paired scores on W023–040."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recenter import load
from recenter_demo import CASES
from recenter_eval import published, read_table
from review_score import use_scorer
from ripple import Surface

RESULTS = Path(__file__).resolve().parent / "results"


def draw(windings, volume, dest):
    from surfnet.eval.score import credit

    canvas = Image.new("L", (1520, 920), 255)
    pen = ImageDraw.Draw(canvas)
    model = load()

    def label(x, y, text, size=24, bold=False, anchor="lm"):
        for family in (
            ("arialbd.ttf", "DejaVuSans-Bold.ttf")
            if bold
            else ("arial.ttf", "DejaVuSans.ttf")
        ):
            try:
                face = ImageFont.truetype(family, size)
                break
            except OSError:
                pass
        else:
            face = ImageFont.load_default(size)
        pen.text((x, y), str(text), fill=0, font=face, anchor=anchor)

    label(38, 45, "W059   /   Two requests at one site", 35, True)
    label(
        38, 95, "The approved edge is on the left. Darker cells have lower credit.", 23
    )
    for x, method in zip((350, 686), ("Phase", "Refined")):
        label(x, 156, method, 27, True, "mm")
    for i, case in enumerate(CASES.values()):
        path = windings / "cases" / case
        info = json.loads((path / "case.json").read_bytes())
        row, scores = published(path, volume, model)
        n = info["case"]["size"]
        with np.load(path / "arrays.npz") as data:
            mask = data["S"]
        y = 192 + 356 * i
        label(38, y + 102, f"{n} columns", 25, True)
        label(38, y + 143, f"{n * 0.04746:.2f} mm", 24)
        for x, method in zip((350, 686), ("phase", "refined")):
            value = scores[method]
            a = credit(
                value["error"][mask], value["covered"][mask], info["spacing_vox"]
            ).reshape(n, n)
            image = Image.fromarray(np.rint(255 * a).astype("u1"))
            canvas.paste(
                image.resize((270, 270), Image.Resampling.NEAREST), (x - 135, y)
            )
            pen.rectangle((x - 136, y - 1, x + 135, y + 270), outline=0, width=2)
            label(x, y + 306, f"{row[method] * 100:.2f}", 27, True, "mm")
    pen.line((885, 26, 885, 891), 0, width=2)
    rows = read_table(RESULTS / "recenter-transfer.csv")
    label(932, 45, "Transfer across 18 windings", 35, True)
    label(932, 95, "Mean change in score over three requests", 23)
    x0 = 1125
    scale = 21
    for tick in (-4, 0, 4, 8, 12):
        x = x0 + tick * scale
        label(x, 156, f"{tick:+d}" if tick else "0", 22, False, "mm")
        pen.line((x, 182, x, 861), fill=0 if tick == 0 else 218, width=2)
    for i, site in enumerate(sorted({r["site"] for r in rows})):
        y = 202 + 38 * i
        change = 100 * np.mean(
            [r["refined"] - r["phase"] for r in rows if r["site"] == site]
        )
        label(933, y, site[-4:].upper(), 22)
        x = round(x0 + change * scale)
        pen.line((x0, y, x, y), 0, width=3)
        pen.ellipse(
            (x - 6, y - 6, x + 6, y + 6),
            fill=0 if change > 0 else 255,
            outline=0,
            width=2,
        )
        label(1490, y, f"{change:+.1f}", 22, False, "rm")
    canvas.save(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("windings", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    args = parser.parse_args()
    use_scorer(args.upstream, threads=1)
    draw(args.windings, Surface(args.cache), args.dest)
