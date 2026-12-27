"""Draw matched CT cross sections for a fixed selection of blind test windows."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from bridge import banks, frame
from ct_test import predict_all
from review import contrast, project


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def selections(path):
    scores = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            scores.setdefault(r["id"], {})[r["method"]] = float(r["mean_xyz"])

    def delta(k):
        return scores[k]["flow"] - scores[k]["smooth"]

    names = sorted({k.split("-")[0] for k in scores})
    # One central-ranked case per scroll and the largest loss overall.
    ids = [sorted([k for k in scores if k.startswith(n + "-")], key=delta)[4] for n in names]
    ids.append(max(scores, key=delta))
    return [(k, scores[k]) for k in ids]


def draw_case(output, y, path, scores, w):
    d = ImageDraw.Draw(output)
    example = np.load(path)
    grid = example["xyz"]
    ct = example["image"].astype(np.float32)
    _, c, n = frame(*banks(grid), 64)
    truth = grid[:, 24:-24]
    masked = grid.copy()
    masked[:, 24:-24] = -1
    models = predict_all(masked, ct, w)
    row = 24
    section = Image.fromarray(contrast(ct[row].T)).resize((400, 120), Image.Resampling.BICUBIC)
    centre = c[:, 8:-8]
    normals = n[:, 8:-8]
    reference = project(centre, normals, truth)
    d.text((25, y + 20), path.stem.split("-")[0], fill="black", font=font(21))
    d.text(
        (25, y + 55),
        f"{scores['smooth']:.2f}  →  {scores['flow']:.2f}",
        fill="black",
        font=font(18),
    )
    d.text((25, y + 85), "mean error (vx)", fill="#555555", font=font(15))
    for x, key, color in [(197, "smooth", "#ffc357"), (614, "flow", "#37f7ef")]:
        output.paste(section, (x, y))
        fit = project(centre, normals, models[key])
        for k in (8, 72):
            d.line([x + 5 * k, y, x + 5 * k, y + 119], fill="#cccccc", width=1)
        for path_values, col in [(fit[row], color), (reference[row], "white")]:
            line = [
                (x + 5 * (8.5 + i), y + 2.5 * (24.5 + float(v))) for i, v in enumerate(path_values)
            ]
            if col == "white":
                for px, py in line[::2]:
                    d.ellipse((px - 2, py - 2, px + 2, py + 2), fill="white", outline="#252525")
            else:
                d.line(line, fill="black", width=5)
                d.line(line, fill=col, width=3)
        v, u = np.indices(fit.shape)
        samples = map_coordinates(ct, [v, u + 8, fit + 24], order=1, mode="nearest")
        render = Image.fromarray(contrast(samples)).resize((160, 120), Image.Resampling.BICUBIC)
        output.paste(render, (1031 if key == "smooth" else 1203, y))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ribbons", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    weights = np.load(Path(__file__).with_name("bridge.npz"))["64"]
    seen = selections(args.csv)
    out = Image.new("RGB", (1388, 1492), "white")
    d = ImageDraw.Draw(out)
    d.text(
        (24, 14), "Tracing the same missing band across eight scrolls", fill="black", font=font(34)
    )
    d.text(
        (25, 64),
        "White dots mark the hidden ATLAS surface. Both paths use the same visible banks. The two views on the right sample CT along each fit.",
        font=font(18),
        fill="black",
    )
    for x, t in [
        (25, "Scroll"),
        (197, "Smoothed cubic"),
        (614, "RectoBridge + CT"),
        (1031, "Cubic"),
        (1203, "CT fit"),
    ]:
        d.text((x, 106), t, font=font(21), fill="black")
    for i, (key, vals) in enumerate(seen):
        y = 145 + i * 137
        if i == 8:
            d.text(
                (25, y + 2), "Largest regression among the 80 windows", font=font(20), fill="black"
            )
            y += 40
        draw_case(out, y, args.ribbons / (key + ".npz"), vals, weights)
        print(key)
    d.text(
        (25, 1420),
        "Row 25 of 48. Sections follow local normals. Values at left average all 3,072 masked nodes. Surface views use local contrast.",
        font=font(17),
        fill="black",
    )
    d.text(
        (25, 1451),
        "CT adapted from Angelotti et al., Vesuvius Challenge (2026), CC BY-NC 4.0. Reference grids from Samir Lerognon, ATLAS-15k.",
        font=font(17),
        fill="black",
    )
    out.save(args.output)


if __name__ == "__main__":
    main()
