"""Prepare the CT comparison and the ready-to-open segment collection."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from plates import font
from radial import export
from radial_views import WINDOWS
from turn_book import encode


def cases(work):
    for j, y, x, r, _, name in WINDOWS:
        with np.load(work / f"view-{j}.npz") as d:
            comp = ("VOLUTA " if name[0] == "T" else "t2 ") + name
            off = d["offsets"]
            measured = int(np.isfinite(off).sum())
            yield {
                "chart": j,
                "row": y,
                "column": x,
                "radius": r,
                "comparison": comp,
                "center": d["center"].tolist(),
                "lower": d["lower"].tolist(),
                "within3": int((abs(off) <= 3).sum()),
                "measured": measured,
                "total": off.size,
                "offsets": np.where(np.isfinite(off), np.rint(off * 100), -9999)
                .astype(int)
                .tolist(),
                "ours": encode(d["ours"]),
                "other": encode(d["other"]),
                "xy": [
                    {
                        "image": encode(xy),
                        "ours": d[f"ours{k}"].tolist(),
                        "other": d[f"other{k}"].tolist(),
                    }
                    for k, xy in enumerate(d["xy"])
                ],
            }


def section(d, key, side):
    im = Image.fromarray(d["xy"][8]).convert("RGB").resize((side * 2, side * 2))
    draw = ImageDraw.Draw(im)
    for line in d[key + "8"]:
        points = tuple((line.ravel() + 0.5) * 2 * side / len(d["xy"][8]))
        draw.line(points, fill="black", width=7)
    for line in d[key + "8"]:
        points = tuple((line.ravel() + 0.5) * 2 * side / len(d["xy"][8]))
        draw.line(points, fill="white", width=3)
    return im.resize((side, side), Image.Resampling.LANCZOS)


def plate(work, items, path):
    side = 408
    step = side + 14
    page = Image.new("RGB", (step * 4 + 42, (side + 76) * 3 + 86), "white")
    draw = ImageDraw.Draw(page)
    for i, title in enumerate(
        (
            "Comparison texture",
            "RectoBridge texture",
            "Comparison in XY",
            "RectoBridge in XY",
        )
    ):
        draw.text((28 + i * step, 14), title, font=font(30), fill="black")
    for line, i in enumerate((0, 1, 6)):
        info = items[i]
        j = info["chart"]
        with np.load(work / f"view-{j}.npz") as d:
            top = 68 + line * (side + 76)
            caption = (
                f"Sheet {j:04}    /    {info['comparison']}    /    z = {info['center'][2]}    /    "
                f"{100 * info['within3'] / info['total']:.1f}% within 3 radial voxels"
            )
            draw.text((28, top), caption, font=font(25), fill="black")
            for col, key in enumerate(("other", "ours")):
                im = Image.fromarray(d[key]).resize(
                    (side, side), Image.Resampling.LANCZOS
                )
                page.paste(im, (28 + step * col, top + 42))
                page.paste(section(d, key, side), (28 + step * (col + 2), top + 42))
    draw.text(
        (28, page.height - 42),
        "PHerc0139    /    Matched CT samples at 9.362 µm per voxel    /    White lines follow the mesh through the central slice.",
        font=font(21),
        fill="black",
    )
    page.save(path, quality=92)


def kit(out):
    with (
        TemporaryDirectory() as td,
        ZipFile(out / "radial-vc3d.zip", "x", compression=ZIP_DEFLATED) as bundle,
    ):
        root = Path(td) / "segments"
        export(out / "radial-agreed.zip", root)
        for d in sorted(root.iterdir()):
            uid = d.name.replace("sheet-", "RB0139-")
            for f in sorted(d.iterdir()):
                name = "segments/" + uid + "/" + f.name
                if f.name == "meta.json":
                    meta = json.loads(f.read_text())
                    meta["uuid"] = uid
                    bundle.writestr(name, json.dumps(meta, indent=2) + "\n")
                else:
                    bundle.write(f, name)
        with ZipFile(out / "radial-agreed.zip") as src:
            bundle.writestr("index.json", src.read("index.json"))
        for tag in ["agreed", "isolated", "agreement"]:
            file = out / f"radial-{tag}.csv"
            bundle.write(file, file.name)
        bundle.writestr(
            "README.txt",
            """RectoBridge    PHerc0139    20250728140407    9.362 microns

Each subfolder of segments/ holds one geometry in TIFXYZ format.
Use a separate volume package for review. Do not overwrite existing work.
Coordinates are level-zero XYZ. Row spacing is 12 voxels. Angular spacing
varies with radius. Use XYZ coordinates for distances and area.
No texture or flattening is included. The mesh ID is RB0139-####. Join
the numeric suffix to id in radial-agreed.csv and then isolated_id to id
in radial-isolated.csv to obtain the original scan chart.

These are proposed patches from an M7 mask. Each retained vertex is more
than 8 voxels from 37 t2 registrations and other radial scan charts.
A second reconstruction (VOLUTA T043 to T050) passes within 3 voxels of
each vertex on a face with four mark-1 corners. Check the CT before use.

Data, modifications, credit and license are recorded in index.json.
https://github.com/sqa2022/rectobridge/blob/main/RADIAL.md
""",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kit", action="store_true")
    a = p.parse_args()
    data = list(cases(a.work))
    plate(a.work, data, a.out / "radial.jpg")
    template = Path(__file__).with_name("radial.html").read_text(encoding="utf8")
    (a.out / "radial.html").write_text(
        template.replace("__EXAMPLES__", json.dumps(data, separators=(",", ":"))),
        encoding="utf8",
    )
    if a.kit:
        kit(a.out)
