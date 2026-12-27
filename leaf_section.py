"""Make a registered detail of the T048 / T049 crossing for the project page."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from leaf_bind import lattice
from leaf_blend import mix
from leaf_book import FAN, grey, projections, reference_texture, section, unpack
from leaves import CHARTS, SCAN, Window
from radial import sheets
from stitch_ct import Raw


def trace(image, x, y, method, page, theta, light):
    draw = ImageDraw.Draw(image)
    prev = None
    for i, r in enumerate(page[method][24]):
        if not np.isfinite(r):
            prev = None
            continue
        phi = theta[i] - theta.mean()
        pt = (
            x + 2 * (450 - r * np.sin(phi) - 570),
            y + 2 * (r * np.cos(phi) - 1220 - 165),
        )
        if prev is not None:
            draw.line([prev, pt], fill=0 if light else 255, width=7)
            draw.line([prev, pt], fill=255 if light else 0, width=3)
        prev = pt


def plate(cache, raw, fit, out):
    grid = next(sheets(SCAN))[0]
    z, theta = lattice(Window(), grid)
    volume = Raw(cache, full=cache)
    with ZipFile(out / "leaf-rays.zip") as a:
        a48, a49 = [unpack(a, t) for t in [48, 49]]
    cut = (
        section(volume, grid, z[24], theta.mean())
        .crop((570, 165, 890, 345))
        .resize((640, 360))
    )
    chart = CHARTS[49]
    ink, ct = projections(a49, raw, fit, chart)
    ct.append(reference_texture(volume, grid, a49, z, theta))
    pred, ok = mix(raw, fit, chart, a49["seed"], a49["fit"])
    ink[1] = grey(pred[:, ::-1], ok[:, ::-1])
    result = Image.new("L", (1480, 890), 255)
    pen = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=27)
    small = ImageFont.load_default(size=22)
    for i, (k, title) in enumerate(
        zip(FAN, ["Original", "Joint fit", "VOLUTA"], strict=True)
    ):
        x = 15 + i * 488
        pen.text((x, 9), title, font=font, fill=0)
        for j, v in enumerate([ct[i], ink[i]]):
            panel = v.resize((230, 243), Image.Resampling.LANCZOS)
            result.paste(panel, (x + j * 238, 53))
        pen.text((x, 304), "T049 surface", font=small, fill=0)
        pen.text((x + 238, 304), ["V5", "Combined", "Studio"][i], font=small, fill=0)
        zoom = cut.copy()
        trace(zoom, 0, 0, k, a48, theta, False)
        trace(zoom, 0, 0, k, a49, theta, True)
        ring = ImageDraw.Draw(zoom)
        phi = theta[24] - theta.mean()
        for surface in (a48, a49):
            r = surface[k][24, 24]
            u = 2 * (450 - r * np.sin(phi) - 570)
            v = 2 * (r * np.cos(phi) - 1220 - 165)
            ring.ellipse((u - 7, v - 7, u + 7, v + 7), outline=0, width=4)
            ring.ellipse((u - 6, v - 6, u + 6, v + 6), outline=255, width=2)
        result.paste(zoom.resize((468, 263), Image.Resampling.LANCZOS), (x, 352))
        gap = a49[k][24, 24] - a48[k][24, 24]
        pen.text((x, 627), f"T049 - T048     {gap:+.1f} voxels", font=small, fill=0)
    # Show the original slice without traces as a visual check on the two profiles.
    result.paste(cut.resize((354, 199), Image.Resampling.LANCZOS), (15, 677))
    pen.text((397, 691), "PHerc0139     /     Z 6996", font=font, fill=0)
    pen.text(
        (397, 745),
        "Black follows T048. White follows T049. The outside of the roll is below.",
        font=small,
        fill=0,
    )
    pen.text(
        (397, 787),
        "The circles mark the two points used to measure the gap.",
        font=small,
        fill=0,
    )
    pen.text(
        (397, 829),
        "In the offline reader, choose Show a crossing to step through the neighbouring cuts.",
        font=small,
        fill=0,
    )
    result.save(out / "leaves-crossing.jpg", quality=95, optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "original", "revised", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    plate(a.cache, a.original, a.revised, a.out)
