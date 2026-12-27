"""Package the winding meshes and registered CT comparisons for offline inspection."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from front import angles
from head_to_head import write_table
from plates import font
from turn_render import CENTRES, NAMES, meshes
from turn_test import TURNS, compare

ROOT = Path(__file__).resolve().parent
HUES = ["#ffb361", "#29f4de", "#ffffff"]


def b64(blob, kind="webp"):
    return f"data:image/{kind};base64," + base64.b64encode(blob).decode("ascii")


def encode(im, kind="webp"):
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, format=kind, quality=92)
    return b64(buf.getvalue(), kind)


def colors(delta, test, fixed):
    rgb = np.full(test.shape + (3,), 255, "u1")
    rgb[test] = [34, 119, 115]
    rgb[test & (delta > 2)] = [236, 175, 81]
    rgb[test & (delta > 6)] = [179, 56, 38]
    rgb[fixed] = [24, 32, 32]
    return rgb


def page(refs, work, panels, name, centre, stats):
    fields, common, fixed = meshes(refs, work, name)
    g = fields[2]
    n = angles(g, g[..., 2] > 0).reshape(g.shape)
    out = panels / name
    with np.load(out / "detail.npz") as pack:
        lines = [
            [pack[f"{key}{i}"].tolist() for i in range(len(pack["cuts"]))]
            for key in NAMES
        ]
        payload = {
            "lo": pack["lo"].tolist(),
            "near": [encode(im) for im in pack["textures"]],
            "cuts": [encode(im, "png") for im in pack["cuts"]],
            "lines": lines,
            "pins": stats[0]["pins"],
            "held": stats[0]["hidden"],
            "area": stats[0]["cm2"],
            "distance": [s["mean"] for s in stats],
            "box": [(centre[1] - 24) * 5, (centre[0] - 24) * 5, 48 * 5],
            "pano": [b64((out / (key + ".webp")).read_bytes()) for key in NAMES],
            "errors": [
                encode(
                    colors(np.abs(((q - g) * n).sum(2)), common & ~fixed, fixed), "png"
                )
                for q in fields
            ],
        }
        cc = pack["correlations"].tolist()
    template = (ROOT / "turn_view.html").read_text(encoding="utf8")
    display = name.split("_")[1].upper()
    html = template.replace("__TURN__", display).replace(
        "__DATA__", json.dumps(payload, separators=(",", ":"))
    )
    return html, cc


def overlay(planes, lines, color):
    im = (
        Image.fromarray(planes)
        .convert("RGB")
        .resize((663, 483), Image.Resampling.BILINEAR)
    )
    draw = ImageDraw.Draw(im)
    for tone, width in [("black", 6), (color, 3)]:
        for pair in lines:
            draw.line(tuple(((pair + 0.5) * 3).ravel()), fill=tone, width=width)
    return im


def plate(
    panels,
    out,
    rows,
    titles=("Cubic interpolation", "Phase fit", "Reference trace"),
    filename="turns.png",
):
    paper = Image.new("RGB", (1536, 1670), "white")
    draw = ImageDraw.Draw(paper)

    def label(x, y, s, size, ink="#12232b"):
        draw.text((x, y), s, font=font(size), fill=ink, anchor="lt")

    label(33, 27, "Tracing four windings from a sparse grid", 43)
    label(
        34,
        90,
        "PHerc0139    /    one control every eight rows and columns    /    9.21 mm crops at native resolution",
        24,
    )
    xs = [277, 691, 1105]
    for x, title in zip(xs, titles, strict=True):
        label(x, 144, title, 25)
    for i, name in enumerate(TURNS):
        top = 190 + i * 356
        draw.line((33, top, 1503, top), fill="#b4bec0", width=1)
        label(33, top + 21, name[-4:].upper(), 31)
        label(33, top + 75, f"{rows[2 * i]['cm2']:.2f} cm² checked", 19)
        label(33, top + 131, "3D error, voxels", 18)
        label(
            33,
            top + 164,
            f"{rows[2 * i]['mean']:.2f}  →  {rows[2 * i + 1]['mean']:.2f}",
            28,
        )
        with np.load(panels / name / "detail.npz") as d:
            cuts = d["cuts"]
            mid = len(cuts) // 2
            label(33, top + 242, f"XY at z = {d['lo'][2] + 2 * mid}", 18)
            label(33, top + 275, "2.07 mm across", 18)
            for j, x in enumerate(xs):
                texture = Image.fromarray(d["textures"][j][270:690, :]).resize(
                    (393, 172), Image.Resampling.LANCZOS
                )
                paper.paste(texture, (x, top + 14))
                tile = overlay(cuts[mid], d[f"{NAMES[j]}{mid}"], HUES[j])
                paper.paste(
                    tile.crop((0, 117, 663, 365)).resize(
                        (393, 147), Image.Resampling.LANCZOS
                    ),
                    (x, top + 191),
                )
    label(
        33,
        1620,
        "Surface texture and XY cut share a centre. Left column reports the full winding, excluding controls.",
        21,
    )
    paper.save(out / filename)


def archive(work, out):
    with zipfile.ZipFile(
        out / "PHerc0139-w056-w059.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for name in TURNS:
            for kind in ("pins", "fit"):
                folder = work / name / (kind + ".tifxyz")
                prefix = f"PHerc{name}-{kind}.tifxyz"
                for item in ("x.tif", "y.tif", "z.tif", "meta.json"):
                    data = (folder / item).read_bytes()
                    if item == "meta.json":
                        data = json.dumps(
                            {**json.loads(data), "uuid": prefix}, indent=2
                        ).encode()
                    z.writestr(prefix + "/" + item, data)
        z.writestr("NOTICE.md", (ROOT / "NOTICE.md").read_bytes())
        z.writestr(
            "README.txt",
            "PHerc0139 / 20250728140407 / 9.362 um. Each pins.tifxyz contains the sparse control grid. Each fit.tifxyz is a reconstructed surface for review. Preserve the reference traces. See https://github.com/sqa2022/rectobridge/blob/main/WINDINGS.md for validation, attribution and limitations.\n",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--plate-only", action="store_true")
    args = p.parse_args()
    out = args.out
    (out / "turns").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, centre in zip(TURNS, CENTRES, strict=True):
        stats = list(compare(args.refs, args.work, name))
        if not args.plate_only:
            html, cc = page(args.refs, args.work, args.panels, name, centre, stats)
            (out / "turns" / (name + ".html")).write_text(html, encoding="utf8")
            for r, x in zip(stats, cc, strict=True):
                r["local_texture_corr"] = x
        rows.extend(stats)
    plate(args.panels, out, rows)
    if not args.plate_only:
        write_table(out / "turns.csv", rows)
        archive(args.work, out)


if __name__ == "__main__":
    main()
