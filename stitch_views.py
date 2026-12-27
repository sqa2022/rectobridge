"""Build the linked CT and papyrus plate for the three W047 review sites."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from radial_agreement import voluta
from review import contrast
from stitch_ct import WINDOWS, Raw
from stitch_data import frame, gather
from stitch_study import OFFSET, TARGET, fit
from turn_render import section
from turn_test import reference

COLS = ("Registered W047", "Both ends anchored", "Next ridge")
DEPTH = 32
PITCH = 5


def crop(g, lo, hi):
    """Crop for intersection only. Keep the first ring of vertices outside."""
    mask = ((g >= lo - 40) & (g < hi + 40)).all(2)
    y, x = np.where(mask)
    if not len(y):
        raise ValueError("No mesh within window")
    return g[max(y.min() - 1, 0) : y.max() + 2, max(x.min() - 1, 0) : x.max() + 2]


def texture(volume, g, origin):
    size = (len(g) - 1) * PITCH + 1
    y, x = np.indices((size, size), dtype="f4") / PITCH
    coords = [
        map_coordinates(a, (y, x), order=1) - b
        for a, b in zip(g.transpose(2, 0, 1), origin, strict=True)
    ]
    im = map_coordinates(volume, coords[::-1], order=1, cval=np.nan)
    if not np.isfinite(im).all():
        raise ValueError("The chosen texture crosses a CT boundary")
    return im


def render(raw, j, meshes, n, target):
    center = np.array(WINDOWS[j])
    width = (132, 132, 110)[j]
    half = np.array([width, width, 158 if j == 0 else 124])
    vol, lo = raw.box(center, half)
    r = (24, 18, 19)[j]
    source = meshes[0]
    y, x = np.unravel_index(
        np.sum((source - center) ** 2, axis=2).argmin(), source.shape[:2]
    )
    box = np.s_[y - r : y + r + 1, x - r : x + r + 1]
    nodes = [g[box] for g in meshes]
    samples = nodes + [g + OFFSET * n[box] for g in nodes[1:]]
    textures = contrast(np.stack([texture(vol, g, lo) for g in samples]))
    xy = contrast(vol[half[2] - DEPTH : half[2] + DEPTH + 1])
    traces = []
    for g in [*meshes, target]:
        local = crop(g, lo, center + half + 1)
        seq = []
        for dz in range(-DEPTH, DEPTH + 1):
            segments = section(local, center[2] + dz, lo[:2])
            keep = ((segments.max(1) >= 0) & (segments.min(1) <= 2 * width)).all(1)
            seq.append(np.rint(segments[keep] * 100).astype(int).reshape(-1).tolist())
        traces.append(seq)
    return {
        "center": center.tolist(),
        "xy": xy,
        "nodes": np.rint(np.array(nodes) * 100).astype(int).tolist(),
        "textures": textures,
        "traces": traces,
        "corner": [int(y - r), int(x - r)],
    }


def picture(im):
    data = io.BytesIO()
    Image.fromarray(im).save(data, format="JPEG", quality=94, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def strip(row):
    return {
        **row,
        "xy": [picture(v) for v in row["xy"]],
        "textures": [picture(v) for v in row["textures"]],
    }


def plate(rows, dest):
    size = 404
    page = Image.new("RGB", (3 * size + 80, 3 * (2 * size + 66) + 135), "white")
    pen = ImageDraw.Draw(page)

    def label(x, y, text, pt):
        pen.text(
            (x, y),
            text,
            font=ImageFont.load_default(size=pt),
            fill="black",
            anchor="lt",
        )

    label(20, 16, "Where W047 leaves the sheet", 32)
    label(
        20,
        62,
        "Surface texture above, axial CT below      /      Gold    fitted path          Cyan    VOLUTA T047          /      PHerc0139, 9.362 microns per voxel",
        18,
    )
    for idx, title in enumerate(COLS):
        label(20 + idx * (size + 20), 105, title, 23)
    for idx, row in enumerate(rows):
        for k in range(3):
            x = 20 + k * (size + 20)
            y = 182 + idx * (2 * size + 66)
            im = (
                Image.fromarray(row["textures"][[0, 3, 4][k]])
                .convert("RGB")
                .resize((size, size))
            )
            page.paste(im, (x, y))
            tile = Image.fromarray(row["xy"][DEPTH]).convert("RGB")
            zoom = 4
            layer = tile.resize((tile.width * zoom, tile.height * zoom))
            draw = ImageDraw.Draw(layer)
            for plane, color in [(3, "#47f5fe"), (k, "#ffd657")]:
                a = np.array(row["traces"][plane][DEPTH]).reshape(-1, 4)
                for ink, thickness in (("black", 8), (color, 5)):
                    for line in a:
                        draw.line(
                            tuple((line / 100 + 0.5) * zoom), fill=ink, width=thickness
                        )
            page.paste(
                layer.resize((size, size), Image.Resampling.LANCZOS), (x, y + size + 4)
            )
            if not k:
                label(x, y - 30, "XYZ  " + ", ".join(map(str, row["center"])), 17)
    page.crop((0, 0, page.width, 182 + 2 * size + 24)).save(
        dest / "stitch-start.jpg", quality=95, subsampling=0
    )
    page.save(dest / "stitch.jpg", quality=95, subsampling=0)


def publish(rows, dest):
    plate(rows, dest)
    data = [strip(row) for row in rows]
    html = Path(__file__).with_name("stitch.html").read_text(encoding="utf-8")
    (dest / "stitch.html").write_text(
        html.replace("/*SITES*/", json.dumps(data, separators=(",", ":"))),
        encoding="utf-8",
    )


def build(m7, windings, turns, raw, lib, dest):
    p, n = frame(windings, 47)
    grids = fit(lib, p, n, gather(m7, p, n))
    np.testing.assert_array_equal(grids[2], reference(dest / "segments", "RB047-sheet"))
    t = voluta(turns, TARGET[47], False)
    publish([render(raw, j, grids, n, t) for j in range(len(WINDOWS))], dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = args.root
    build(
        root / "m7",
        root / "windings",
        root / "turns",
        Raw(root / "slices"),
        args.library,
        args.out,
    )
