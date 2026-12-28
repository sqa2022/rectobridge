"""Build an offline CT reading room. Each turn loads on demand via a local script."""

import argparse
import csv
import json
import shutil
from base64 import b64encode
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from leaf_book import CREDIT, grey, jpeg
from sheet_field import Field
from turn_test import reference


def write(folder, name, data):
    literal = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (folder / (name + ".js")).write_text(
        "window.loadSheet(" + literal + ");\n", encoding="utf-8"
    )


def packed(points, good, channels, step):
    """Quarter-voxel XY and half-voxel Z coordinates, then two review bytes."""
    q = np.clip(np.rint(points[::step, ::step] * [4, 4, 2]), 0, 65535).astype("<u2")
    q[~good[::step, ::step]] = 0
    state = channels[::step, ::step].astype("u1")
    data = np.concatenate([q.view("u1"), state], axis=2)
    return {
        "grid": [*data.shape[:2]],
        "stride": step,
        "data": b64encode(data.tobytes()).decode("ascii"),
    }


def save_turn(turns, fits, ink, field, j, out):
    name = f"PHerc0139_t{j:03}"
    mesh = reference(turns, name)
    valid = mesh[..., 2] > 0
    mark = tifffile.imread(turns / name / "source-mark.tif")
    risk = tifffile.imread(turns / name / "review.tif")
    delta = np.load(fits / f"t{j:03}.npy")
    if (
        delta.shape != valid.shape
        or mark.shape != valid.shape
        or risk.shape != valid.shape
    ):
        raise ValueError("Different turn dimensions")
    with Image.open(ink / (name + ".jpg")) as im:
        if im.size != (valid.shape[1] * 4, valid.shape[0] * 4):
            raise ValueError("Ink and surface dimensions disagree")
        pic = im.convert("L")
        pic.thumbnail((2100, 2400), Image.Resampling.LANCZOS)
        # Use one transfer function across all 118 turns.
        view = jpeg(pic, 90)
    density = field.sample(mesh)[..., 0]
    change = np.rint(delta * 40 + 128).astype("u1")
    channels = np.stack([change, mark + 8 * (risk > 0)], 2)
    masks = np.where(risk > 0, 54, 242)
    masks = np.where((mark != 1) & (risk > 0), 0, np.where((mark != 1), 143, masks))

    def layer(a):
        return jpeg(Image.fromarray(np.where(valid, a, 255).astype("u1")), 94)

    ids = f"t{j:03}"
    record = dict(
        id=ids,
        title=f"T{j:03}",
        size=list(valid.shape),
        pictures=[view, layer(255 - density), layer(change), layer(masks)],
        **packed(mesh, valid, channels, 4),
    )
    write(out, ids, record)


def crop(src, path, stats, out, series="f"):
    with np.load(src) as a, np.load(path / src.name) as b:
        good = a["valid"]
        pts = a["xyz"]
        flip = bool(b["flip"])
        old, new = b["old"], b["new"]

        def picture(im):
            if flip:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return jpeg(im, 93)

        mapped = np.where(np.isfinite(old), b["studio"], 215).astype("u1")
        pictures = [
            picture(grey(a["texture"], good, ink=False)),
            picture(grey(a["ink"], good)),
            picture(Image.fromarray(mapped)),
            picture(
                Image.fromarray(
                    np.where(
                        np.isfinite(new), np.maximum(0, 250 - 40 * abs(new)), 200
                    ).astype("u1")
                )
            ),
        ]
        deltas = np.stack((old, new), 2)
        channels = np.where(
            np.isfinite(deltas), np.clip(np.rint(128 + 8 * deltas), 1, 255), 0
        ).astype("u1")
        if flip:
            pts, good, channels = pts[:, ::-1], good[:, ::-1], channels[:, ::-1]
        turn = int(b["turn"])
        ids = f"{series}{turn:03}"
        write(
            out,
            ids,
            dict(
                id=ids,
                title=f"T{turn:03}",
                size=list(good.shape),
                pictures=pictures,
                stats=stats,
                **packed(pts, good, channels, 4),
            ),
        )
    return turn


def rows(src):
    with src.open() as f:
        return list(csv.DictReader(f))


def install(out):
    sections = out / "assets" / "sections.js"
    if not sections.exists():
        sections.write_text("window.sections={};\n", encoding="utf8")
    for name in ["reading_room.html", "reading_room.js", "reading_room.css"]:
        shutil.copyfile(
            Path(__file__).with_name(name),
            out / ("index.html" if name.endswith(".html") else name),
        )


def build(a):
    out = a.output / "assets"
    out.mkdir(exist_ok=True, parents=True)
    field = Field(a.field, a.lib)
    meta = {
        "credit": CREDIT,
        "turns": rows(a.fits / "turns.csv"),
        "refs": rows(a.fits / "t2.csv"),
        "scans": [],
        "crops": [],
        "long": [],
    }
    for scan in a.scans:
        meta["scans"].append(
            {**rows(scan / "scan.csv")[0], **rows(scan / "atlas.csv")[0]}
        )
    for r in rows(a.compare / "comparison.csv"):
        j = crop(a.crops / (r["crop"] + ".npz"), a.compare, r, out)
        meta["crops"].append(j)
    if a.long:
        folder, comparison = a.long
        for r in rows(comparison / "comparison.csv"):
            j = crop(folder / (r["crop"] + ".npz"), comparison, r, out, "l")
            meta["long"].append(j)
    for j in range(1, 119):
        if a.reuse_turns and (out / f"t{j:03}.js").exists():
            continue
        save_turn(a.turns, a.fits, a.ink, field, j, out)
        if j % 10 == 0:
            print(j, flush=True)
    (out / "book.js").write_text(
        "window.book=" + json.dumps(meta, allow_nan=False) + ";\n", encoding="utf-8"
    )
    install(a.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["turns", "fits", "ink", "field", "lib", "crops", "compare", "output"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("--scans", type=Path, nargs="*", default=[])
    parser.add_argument("--long", type=Path, nargs=2)
    parser.add_argument(
        "--reuse-turns",
        action="store_true",
        help="Update the overview only when the 118 input turns have not changed",
    )
    args = parser.parse_args()
    build(args)
