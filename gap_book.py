"""Pack gap candidates, comparison flags and matched cross sections for offline review."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

from gap_views import WINDOWS
from plates import font
from repair import read_mesh
from turn_book import encode

ROOT = Path(__file__).resolve().parent
INK = ["#009eff", "#ef7b16"]


def inventory(clear, flags):
    with (clear / "clearance.csv").open() as f:
        table = list(csv.DictReader(f))
    rows = []
    for e in table:
        if not int(e["vertices8"]):
            continue
        name = "clear-" + e["file"]
        g = read_mesh(clear / name, native=False)[0]
        mask = g[..., 2] > 0
        groups, _ = label(mask)
        mark = np.zeros(mask.sum(), "u1")
        if 43 <= int(e["lower"]) <= 49:
            mark = np.load(flags / (name + ".npy"))
        # Pixel indices and quarter-voxel XYZ coordinates. Keep exact floats in TIFXYZ.
        values = np.column_stack(
            [np.argwhere(mask), np.rint(g[mask] * 4), mark, groups[mask]]
        )
        if not (0 <= values.min() and values.max() <= 65535):
            raise ValueError("Outside the range of the compact coordinate table")
        data = base64.b64encode(values.astype("<u2").tobytes()).decode("ascii")
        rows.append(
            {
                "name": name,
                "a": int(e["lower"]),
                "k": int(e["count"]),
                "j": int(e["slot"]),
                "h": mask.shape[0],
                "w": mask.shape[1],
                "area": float(e["patch_cm2"]),
                "data": data,
                "n": len(values),
            }
        )
    return sorted(rows, key=lambda r: -r["area"])


def windows(cuts):
    for idx, (a, k, y, x, _, _, r) in enumerate(WINDOWS):
        with np.load(cuts / f"cut-{idx}.npz") as data:
            tex = data["texture"] if r else []
            stack = data["stack"]
            contours = [
                [data[f"m{j}z{i}"].tolist() for j in range(k * 2 + 2)]
                for i in range(len(stack))
            ]
            yield {
                "a": a,
                "k": k,
                "y": y,
                "x": x,
                "origin": data["lo"].tolist(),
                "pt": data["pt"].tolist(),
                "radius": r,
                "images": [encode(im, "png") for im in stack],
                "tex": [encode(im, "png") for im in tex],
                "lines": contours,
            }


def cut_image(stack, k, side, box, anchors=False):
    z = 8
    h, w = stack["stack"][z].shape
    image = (
        Image.fromarray(stack["stack"][z])
        .convert("RGB")
        .resize(box, Image.Resampling.BILINEAR)
    )
    draw = ImageDraw.Draw(image)
    if anchors:
        for j in (2 * k, 2 * k + 1):
            for line in stack[f"m{j}z{z}"]:
                draw.line(
                    [tuple(q) for q in ((line + 0.5) * box / [w, h])],
                    fill="white",
                    width=2,
                )
    if side is not None:
        for j in range(k):
            for line in stack[f"m{side * k + j}z{z}"]:
                draw.line(
                    [tuple(q) for q in ((line + 0.5) * box / [w, h])],
                    fill=INK[j],
                    width=4,
                )
    return image


def plate(folder, out):
    canvas = Image.new("RGB", (1632, 1490), "white")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, s, n=24):
        draw.text((x, y), s, font=font(n), fill="black", anchor="lt")

    text(24, 20, "What sits between W046 and W047?", 44)
    text(
        24,
        84,
        "PHerc0139    /    Matched XY sections at 9.362 µm per voxel    /    Both methods receive the same local count",
        25,
    )
    for i, (y, height) in enumerate([(195, 355), (682, 472)]):
        with np.load(folder / f"cut-{i}.npz") as data:
            k = i + 1
            text(
                24,
                y - 55,
                f"{'One sheet' if i == 0 else 'Two sheets'}     ·     X {data['pt'][0]}     Y {data['pt'][1]}     Z {data['pt'][2]}",
                29,
            )
            for j, title in enumerate(["Raw CT", "Scroll Between", "RectoBridge"]):
                left = 24 + j * 532
                canvas.paste(
                    cut_image(data, k, None if j == 0 else j - 1, (518, height), j > 0),
                    (left, y),
                )
                text(left, y + height + 10, title)
    text(24, 1240, "Surface textures", 30)
    text(24, 1290, "One-sheet window")
    text(24, 1328, "5.37 mm across")
    text(24, 1386, "White lines follow the two")
    text(24, 1420, "registered surfaces.")
    with np.load(folder / "cut-0.npz") as data:
        for j, name in enumerate(["Scroll Between", "RectoBridge"]):
            im = Image.fromarray(data["texture"][j])
            patch = im.crop((0, 167, 561, 396)).resize(
                (518, 211), Image.Resampling.LANCZOS
            )
            x = 556 + 532 * j
            canvas.paste(patch, (x, 1226))
            text(x, 1452, name)
    canvas.save(out / "gap-views.png")


def build(clear, flags, cuts, out):
    charts = inventory(clear, flags)
    samples = list(windows(cuts))
    state = json.dumps([charts, samples], separators=(",", ":"))
    template = (ROOT / "gap_view.html").read_text(encoding="utf8")
    credits = (ROOT / "NOTICE.md").read_text(encoding="utf8")
    html = template.replace("__RESULTS__", state).replace(
        "__CREDIT__", json.dumps(credits).replace("<", r"\u003c")
    )
    (out / "gaps.html").write_text(html, encoding="utf8")
    plate(cuts, out)
    print(
        len(charts), sum(e["n"] for e in charts), sum(len(s["images"]) for s in samples)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clear", "flags", "cuts", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.clear, args.flags, args.cuts, args.out)
