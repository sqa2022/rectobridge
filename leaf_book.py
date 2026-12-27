"""Produce a linked stack reader, contact sheet and eight TIFXYZ patches."""

import argparse
import base64
import csv
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from leaf_bind import lattice
from leaf_blend import assessment, mix
from leaves import CHARTS, SCAN, Window, fitted
from radial import area_cm2, sheets
from radial_audit import write
from repair import write_mesh
from stitch_ct import Raw

CREDIT = "PHerc0139, scan 20250728140407, 9.362 um. CT scan of Herculaneum Papyri by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026). Vesuvius Challenge and EduceLab. M7 20260413222639. Reference surfaces and projected ink from VOLUTA v1.1 by AndreasHad04 with Studio by Priyank Aranke. RectoBridge resampled the volume, fitted ordered surfaces and read their slabs with Domenico Russo's Reader V5. Derived data CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/ . Sources and transformations: https://github.com/sqa2022/rectobridge/blob/main/NOTICE.md"
PLANES = list(range(0, 241, 12))
FAN = ("seed", "fit", "reference")


def unpack(archive, tid):
    with archive.open(f"layer-{tid}.npz") as f, np.load(f) as data:
        return {name: data[name] for name in data.files}


def grey(a, ok=None, ink=True):
    if ok is None:
        ok = np.isfinite(a)
    if ink:
        lo, hi = np.percentile(a[ok], [50, 99.5])
        val = 255 - np.clip((a - lo) * 255 / max(0.00001, hi - lo), 0, 255)
    else:
        val = np.clip((a.astype(float) - 15) * 1.48, 0, 255)
    return Image.fromarray(np.where(ok, val, 216 if ink else 0).astype("u1"))


def jpeg(image, quality=87):
    b = BytesIO()
    image.save(b, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def projections(page, raw, fit, j):
    ink = []
    ct = []
    for folder in (raw, fit):
        with np.load(folder / f"chart-{j:04}.npz") as v:
            ok = v["ok"][:, ::-1]
            ink.append(grey(v["ink"][:, ::-1], ok))
            ct.append(grey(v["surface"][:, ::-1], ok, ink=False))
    ink.append(grey(page["studio"][:, ::-1]))
    return ink, ct


def section(raw, grid, z, middle):
    """A rigid in-plane rotation of an actual XY cut. The outer turn is below."""
    v, u = np.mgrid[1220:1650, -450:450]
    x = grid.cx + v * np.sin(middle) - u * np.cos(middle)
    y = grid.cy + v * np.cos(middle) + u * np.sin(middle)
    a, b = int(x.min()), int(y.min())
    plane = raw.plane(z, (a, b), (int(x.max()) + 2, int(y.max()) + 2))
    values = map_coordinates(plane, (y - b, x - a), order=1)
    return grey(values, ink=False)


def reference_texture(raw, grid, page, z, phi):
    """Centre slice on exactly the same CT as the two candidate surfaces."""
    out = np.full_like(page["reference"], np.nan)
    for i, depth in enumerate(z):
        r = page["reference"][i]
        keep = np.isfinite(r)
        if not keep.any():
            continue
        x = (grid.cx + r * np.sin(phi))[keep]
        y = (grid.cy + r * np.cos(phi))[keep]
        l, t = int(x.min()), int(y.min())
        v = raw.plane(depth, (l, t), (int(x.max()) + 2, int(y.max()) + 2))
        out[i, keep] = map_coordinates(v, (y - t, x - l), order=1)
    return grey(out[:, ::-1], ink=False)


def resized(im, width):
    return im.resize(
        (width, round(im.height * width / im.width)), Image.Resampling.LANCZOS
    )


def fan(page):
    # Eighth-voxel display precision. Zero marks a hole.
    return {
        k: np.rint(8 * np.nan_to_num(page[k][PLANES], nan=0.0)).astype(int).tolist()
        for k in FAN
    }


def bundle(root, archive, raw, fit, grid, stats):
    z, phi = lattice(Window(), grid)
    source = Raw(root, full=root)
    data = {
        "credit": CREDIT,
        "planes": PLANES,
        "layers": [],
        "slices": [jpeg(section(source, grid, z[y], phi.mean()), 90) for y in PLANES],
    }
    canvas = Image.new("L", (1540, 1188), 255)
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=23)
    label = ImageFont.load_default(size=18)
    for i, (tid, num) in enumerate(CHARTS.items()):
        page = unpack(archive, tid)
        ink, ct = projections(page, raw, fit, num)
        mixed, ok = mix(raw, fit, num, page["seed"], page["fit"])
        stats[tid].update(assessment(mixed, ok, page))
        combined = grey(mixed[:, ::-1], ok[:, ::-1])
        ct.append(reference_texture(source, grid, page, z, phi))
        x0, y0 = 12 + 776 * (i // 4), 60 + 283 * (i % 4)
        draw.text((x0, y0 + 117), f"T{tid:03}", fill=0, font=label)
        for k, name in enumerate(("Original", "Combined", "VOLUTA")):
            x = x0 + 57 + 229 * k
            if i % 4 == 0:
                draw.text((x, 15), name, font=title, fill=0)
            panel = combined if k == 1 else ink[k]
            canvas.paste(panel.resize((222, 234), Image.Resampling.LANCZOS), (x, y0))
            if k < 2:
                r = stats[tid]["raw" if k == 0 else "blend"]
                draw.text((x, y0 + 238), f"r = {float(r):.3f}", font=label, fill=0)
        data["layers"].append(
            {
                "turn": tid,
                "chart": num,
                "combined": jpeg(resized(combined, 520), 91),
                "fan": fan(page),
                "ink": [
                    jpeg(resized(im, 520) if k < 2 else im, 91)
                    for k, im in enumerate(ink)
                ],
                "texture": [
                    jpeg(resized(im, 650) if k < 2 else im, 91)
                    for k, im in enumerate(ct)
                ],
                "stats": stats[tid],
            }
        )
    return data, canvas


def export(archive, raw, fit, grid, path):
    with (
        TemporaryDirectory() as tmp,
        ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as out,
    ):
        root = Path(tmp)
        info = []
        for tid, num in CHARTS.items():
            page = unpack(archive, tid)
            tag = f"RB0139-L{tid:03}"
            mesh = fitted(page["fit"], Window(), grid)
            write_mesh(root / "segments" / tag, mesh, scale=0.25)
            with np.load(fit / f"chart-{num:04}.npz") as im:
                ok = im["ok"]
                folder = root / "ink" / tag
                folder.mkdir(parents=True)
                mixed, _ = mix(raw, fit, num, page["seed"], page["fit"])
                grey(mixed[:, ::-1], ok[:, ::-1]).save(folder / "combined.png")
                grey(im["ink"][:, ::-1], ok[:, ::-1]).save(folder / "view.png")
                # Raw projections have the same orientation as the mesh.
                prob = np.rint(np.clip(im["ink"], 0, 1) * 65535).astype("u2")
                Image.fromarray(np.where(ok, prob, np.uint16(0))).save(
                    folder / "probability.png"
                )
                Image.fromarray(ok.astype("u1") * 255).save(folder / "observed.png")
                Image.fromarray(np.isfinite(page["seed"]).astype("u1") * 255).save(
                    folder / "seed.png"
                )
            info.append(
                {"segment": tag, "chart": num, "turn": tid, "area_cm2": area_cm2(mesh)}
            )
        readme = {
            "credit": CREDIT,
            "scan": "20250728140407",
            "coordinates": "Level 0 XYZ. No marks or registration status implied. All surfaces are proposals.",
            "ink": "Mesh (row, col) to raw 16-bit joint probability and observed mask pixels (y, x) = (4*row, 14*col/3). Last nodes are just outside the image. Divide predictions by 65535. Mask zero means not read. view.png (joint) and combined.png (blended) flip x and adjust contrast. seed.png marks original support on the mesh grid.",
            "segments": info,
        }
        out.writestr("source.json", json.dumps(readme, indent=2) + "\n")
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out.write(p, p.relative_to(root).as_posix())


def generate(cache, raw, fit, out):
    grid = next(sheets(SCAN))[0]
    with (out / "leaf-scores.csv").open() as f:
        stats = {int(r["turn"]): r for r in csv.DictReader(f)}
    with ZipFile(out / "leaf-rays.zip") as archive:
        data, poster = bundle(cache, archive, raw, fit, grid, stats)
        export(archive, raw, fit, grid, out / "leaves-vc3d.zip")
    write(
        out / "leaf-blend.csv",
        [
            {
                k: row[k]
                for k in (
                    "turn",
                    "paired",
                    "raw",
                    "fit",
                    "blend",
                    "overlap",
                    "expanded",
                    "blend_full",
                )
            }
            for row in stats.values()
        ],
    )
    html = Path(__file__).with_name("leaves.html").read_text("utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (out / "leaves.html").write_text(
        html.replace("__REPLACE__", payload), encoding="utf-8", newline="\n"
    )
    poster.save(out / "leaves.jpg", quality=94, optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "original", "revised", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    generate(a.cache, a.original, a.revised, a.out)
