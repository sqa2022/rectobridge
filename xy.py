"""Show native XY sections and matched CT renders for the fixed nine plate cases."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ct_test import predict_all
from plates import font, selections
from prepare import Volume
from repair import WEIGHTS
from review import contrast
from texture import render


def plot_case(out, top, ribbon, cache, pool, kernel):
    with np.load(ribbon) as archive:
        record = json.loads(str(archive["row"]))
        truth = archive["xyz"][:, 24:-24]
        masked = archive["xyz"].copy()
        masked[:, 24:-24] = np.nan
        fits = predict_all(masked, archive["image"], kernel)
    vol = Volume(record["scan"], record["scroll"], cache)
    surfaces = {"smooth": fits["smooth"], "flow": fits["flow"], "reference": truth}
    views = render(vol, surfaces, pool)
    levels = contrast(np.stack(list(views.values())))
    centre = np.rint(truth[24, 32]).astype(int)
    lo = centre - [56, 56, 0]
    scan = vol.crop(lo, lo + [112, 112, 1], pool)
    if scan is None:
        raise ValueError("Cut exceeds eligible volume")
    base = (
        Image.fromarray(contrast(scan[0]))
        .resize((240, 240), Image.Resampling.BICUBIC)
        .convert("RGB")
    )
    draw = ImageDraw.Draw(out)
    draw.text((15, top + 20), record["scroll"], font=font(22), fill="black")
    draw.text((15, top + 62), f"z = {centre[2]}", font=font(17), fill="black")
    for i, (name, mesh) in enumerate(surfaces.items()):
        tile = base.copy()
        pen = ImageDraw.Draw(tile)
        visible = np.abs(mesh[..., 2] - centre[2]) <= 1
        for u, v in (mesh[visible, :2] - lo[:2] + 0.5) * 240 / 112:
            pen.ellipse(
                (u - 1.5, v - 1.5, u + 1.5, v + 1.5),
                fill=("#ce5119", "#086eae", "#fff")[i],
                outline="black",
                width=1,
            )
        out.paste(tile, (182 + i * 253, top))
        im = Image.fromarray(levels[i]).resize((216, 162), Image.Resampling.BICUBIC)
        out.paste(im, (952 + i * 229, top + 34))
        if name != "reference":
            mae = np.mean(abs(views[name] - views["reference"]))
            draw.text(
                (952 + i * 229, top + 204),
                f"MAE  {mae:.2f}",
                font=font(17),
                fill="black",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ribbons", type=Path)
    p.add_argument("metrics", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    a = p.parse_args()
    rows = selections(a.metrics)
    out = Image.new("RGB", (1640, 143 + len(rows) * 254), "white")
    draw = ImageDraw.Draw(out)
    draw.text(
        (16, 12),
        "A cross-section through each repair and the texture it recovers",
        font=font(32),
        fill="black",
    )
    draw.text(
        (16, 60),
        "Left, the same XY slice with nodes within one voxel. Right, CT at the 48 × 64 grid points. The reference trace was hidden during fitting.",
        font=font(20),
        fill="black",
    )
    for x, step in [(182, 253), (952, 229)]:
        for i, name in enumerate(("Smoothed cubic", "RectoBridge", "ATLAS reference")):
            draw.text((x + i * step, 101), name, font=font(21), fill="black")
    kernel = np.load(WEIGHTS)["64"]
    with ThreadPoolExecutor(4) as pool:
        for i, (key, _) in enumerate(rows):
            plot_case(
                out, 140 + i * 254, a.ribbons / (key + ".npz"), a.cache, pool, kernel
            )
            print(key, flush=True)
    draw.text(
        (16, 140 + (len(rows) - 1) * 254 + 112),
        "Largest 3D loss",
        font=font(17),
        fill="black",
    )
    out.save(a.output)


if __name__ == "__main__":
    main()
