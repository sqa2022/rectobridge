"""Compare three fits in one physical frame at the first complete site per scroll."""

import argparse
from base64 import b64decode
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from growth_test import point_scores
from march import load
from plates import font
from point_cases import cases
from point_compare import Tracer
from point_pack import examples
from turn_render import section

SIDE = 228
PITCH = 2 * SIDE + 26


def grey(image):
    return Image.fromarray(
        np.clip((image.astype(float) - 10) * 1.55, 0, 255).astype("u1")
    ).resize((SIDE, SIDE), Image.Resampling.BICUBIC)


def frame(mesh):
    return np.array([mesh[28, 20] - mesh[12, 20], mesh[20, 28] - mesh[20, 12]])


def picture(block, mesh, z, reference):
    start = 2
    axial = grey(
        (1 - z % 1) * block[int(z), start:-start, start:-start]
        + (z % 1) * block[int(z) + 1, start:-start, start:-start]
    )
    edges = section(mesh, z, start)
    lines = (edges + 0.5) * SIDE / (129 - 2 * start)
    big = axial.resize((SIDE * 3, SIDE * 3))
    draw = ImageDraw.Draw(big)
    for ink, width in [(0, 12), (255, 5)]:
        for p, q in lines * 3:
            draw.line([tuple(p), tuple(q)], ink, width)
    # Orient textures alike for inspection, without changing any 3D vertex.
    u, _, vh = np.linalg.svd(frame(mesh) @ frame(reference).T)
    y, x = 20 + np.einsum("ij,jkl->ikl", u @ vh, np.mgrid[-14:14:81j, -14:14:81j])
    xyz = np.stack(
        [
            map_coordinates(channel, [y, x], order=1)
            for channel in mesh.transpose(2, 0, 1)
        ]
    )
    tex = map_coordinates(block, xyz[::-1], order=1, mode="constant")
    return big.resize((SIDE, SIDE), Image.Resampling.LANCZOS), grey(tex)


def figures(folder, out):
    truth = {r["id"]: g for r, g in cases()}
    with Tracer(load()) as tracer:
        for i, item in enumerate(examples(folder)):
            if i % 4 == 0:
                sheet = Image.new("L", (3 * PITCH + 10, 4 * (SIDE + 65) + 65), 255)
                draw = ImageDraw.Draw(sheet)
                for k, title in enumerate(
                    ["Earlier fit", "Single-seed growth", "ATLAS-15k"]
                ):
                    u = 18 + PITCH * k
                    draw.text((u, 6), title, font=font(24), fill=0)
                    draw.line((u, 42, u + 2 * SIDE + 6, 42), 0, width=2)
            idx = item["source"].split()[-1]
            data = np.frombuffer(b64decode(item["data"]), "u1").reshape((129,) * 3)
            p = np.array(item["seed"])
            grid = truth[idx] - np.asarray(item["origin"])
            old = np.frombuffer(b64decode(item["old"]), "<f4").reshape(41, 41, 3)
            ref = grid[4:45, 36:77]
            new = tracer.trace(data, p)[0]
            assert np.isclose(point_scores(grid, p, new, 20)[2], item["scores"][1])
            y = 54 + i % 4 * (SIDE + 65)
            for k, g in enumerate([old, new, ref]):
                u = 18 + k * PITCH
                note = (
                    item["name"]
                    + "    "
                    + (
                        f"{100 * item['scores'][k]:.1f}% within 2 voxels"
                        if k < 2
                        else "reference"
                    )
                )
                draw.text((u, y), note, font=font(19), fill=0)
                a, b = picture(data, g, p[2], ref)
                sheet.paste(a, (u, y + 31))
                sheet.paste(b, (u + SIDE + 6, y + 31))
                draw.text((u, y + SIDE + 35), "XY", font=font(14), fill=0)
                draw.text(
                    (u + SIDE + 6, y + SIDE + 35), "Surface", font=font(14), fill=0
                )
            if i % 4 == 3:
                with (out / f"point-{1 + i // 4}.jpg").open("xb") as f:
                    sheet.save(f, "JPEG", quality=95)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    figures(a.cache, a.out)
