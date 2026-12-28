"""Assemble an offline workbench from local builds. No remote assets or telemetry."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from atlas_sample import SCANS
from folio import bundle, prepare
from ribbon import turns
from rim import SCROLLS
from turn_test import reference


def contact_pages(folder, dest, suffix="fit"):
    for t in SCROLLS["PHerc0139"][3]:
        name = f"PHerc0139_t{t:03}"
        q = reference(folder, name)[::2, ::2]
        bundle(
            dest / "data" / (name + "-" + suffix + ".js"), q.astype("<f4", copy=False)
        )
    (dest / "data" / (suffix + ".done")).write_text("118\n")


def ribbons(path, out):
    # One thumbnail column per angular sector. Darkness is occupancy, not ink.
    cols = []
    for grid, i, r, added in turns(path):
        window = Image.fromarray(np.where(r, 0, 255).astype("u1"))
        cols.append(np.asarray(window.resize((12, 155), Image.Resampling.BOX)))
        bundle(out / "data" / f"{path.stem}-{i}.js", r.astype("<u2", copy=False), added)
    image = np.column_stack(cols)
    Image.fromarray(image).save(out / "thumb" / (path.stem + ".png"))
    return {
        "code": path.stem,
        "h": len(r),
        "w": grid.angles,
        "n": len(cols),
        "grid": vars(grid),
    }


def field(folder, code, i, dest):
    with np.load(folder / (code + ".npz")) as f:
        a, xyz, v = f["slab"], f["xyz"], f["valid"]
        chart, row, col = [int(f[k]) for k in ("chart", "row", "column")]
    pr = np.load(folder / (code + "-ink.npy"))
    if (
        a.shape != (21, *v.shape)
        or xyz.shape != (*v.shape, 3)
        or pr.shape != v.shape
        or not np.isfinite(pr).all()
    ):
        raise ValueError("Incompatible CT and score arrays")
    if not np.array_equal(xyz[..., 2] > 0, v):
        raise ValueError("Inconsistent masks")
    name = f"{code}_field{i}"
    bundle(dest / "data" / (name + ".js"), xyz.astype("<f4"), a, pr.astype("<f4"))
    im = Image.fromarray(np.where(v, a[10], 255).astype("u1"))
    im.thumbnail((164, 164))
    im.save(dest / "thumb" / (name + ".jpg"), quality=90)
    return {
        "code": code,
        "index": i,
        "h": v.shape[0],
        "w": v.shape[1],
        "chart": chart,
        "row": row,
        "column": col,
        "profiles": int(v.sum()),
        "z": round(float(np.median(xyz[v, 2])), 2),
    }


def pages(folder):
    records = []
    for sc in SCROLLS:
        with (folder / (sc + ".csv")).open() as f:
            for item in csv.DictReader(f):
                for key in ("h", "w", "turn", "original", "marked", "growth"):
                    item[key] = int(item[key])
                records.append(item)
    return records


def install(dest, records, scans, fields):
    data = {
        "pages": records,
        "scans": scans,
        "fields": fields,
        "contact": (dest / "data" / "fit.done").exists(),
        "smooth": (dest / "data" / "smooth.done").exists(),
        "volumes": {k: v[:3] for k, v in SCROLLS.items()},
    }
    (dest / "catalog.js").write_text(
        "const catalog=" + json.dumps(data, separators=(",", ":")) + ";",
        encoding="utf8",
    )
    for filename in ("scroll_desk.html", "scroll_desk.js", "scroll_desk.css"):
        shutil.copyfile(
            Path(__file__).with_name(filename),
            dest / ("index.html" if filename.endswith("html") else filename),
        )


def build(dest, ribbon, initial, fields, count, contact=None, smooth=None):
    prepare(dest)
    if contact:
        contact_pages(contact, dest)
    if smooth:
        contact_pages(smooth, dest, "smooth")
    records = pages(dest)
    scans = [ribbons(ribbon / (k + ".zip"), dest) for k in SCANS]
    views = [
        field(initial if i == 0 else fields / str(i), k, i, dest)
        for k in SCANS
        for i in range(count + 1)
    ]
    install(dest, records, scans, views)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("dest", "ribbon", "initial", "fields"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--contact", type=Path)
    parser.add_argument("--smooth", type=Path)
    build(**vars(parser.parse_args()))
