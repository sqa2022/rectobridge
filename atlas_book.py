"""Build an offline instrument for exploring M7 sheets and native CT samples."""

import argparse
import base64
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from atlas_profiles import evaluate
from atlas_sample import SCANS
from mates import table
from radial import sheets
from rim import SCROLLS

SECTIONS = 48


def pack(array):
    return base64.b64encode(np.ascontiguousarray(array)).decode("ascii")


def save(path, record):
    with path.open("x", encoding="utf-8") as f:
        f.write("install(")
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
        f.write(")\n")


def row(path):
    with path.open() as f:
        [line] = csv.DictReader(f)
    return line


def survey(code, scan, panels):
    header = row(scan / "scan.csv")
    uv = row(scan / "atlas.csv")
    with ZipFile(panels / "strips.zip") as z:
        strips = json.loads(z.read("index.json"))
    source = strips["source"]
    name = "PHerc" + code
    if header["scan"] != name or source["scan"].split()[0] != name:
        raise ValueError("Scan mismatch")
    return {
        "scan": name,
        "blocks": int(header["blocks"]),
        "scale": int(header["scale"]),
        "dz": strips["grid"]["dz"],
        "angles": strips["grid"]["angles"],
        "charts": int(uv["maps"]),
        "fitted": int(uv["fitted"]),
        "linked_cm2": float(uv["area"]),
        "triangles": int(uv["triangles"]),
        "within10": int(uv["within10"]),
        "panels": len(strips["sheets"]),
        "panel_cm2": strips["cm2"],
        "largest_panel_cm2": max(s["cm2"] for s in strips["sheets"]),
    }


def slices(scan, code, out):
    """Keep chart IDs and local coordinates for each plotted cross-section point."""
    archive = scan / "linked.zip"
    with ZipFile(archive) as z:
        index = json.loads(z.read("index.json"))
    grid = index["grid"]
    extent = max(s["row"] + s["shape"][0] for s in index["sheets"])
    if (
        len(index["sheets"]) >= 65536
        or extent > 65535
        or index["source"]["scan"].split()[0] != "PHerc" + code
    ):
        raise ValueError("Unexpected chart index")
    levels = np.unique(
        np.linspace(0, extent - 1, SECTIONS + 2).round().astype(int)[1:-1]
    )
    # Each record stores the chart ID, local row and column, ray, and radius in eighth voxels.
    sections = [[] for _ in levels]
    for j, (_, _, patch) in enumerate(sheets(archive, allow_strips=True)):
        a, b = levels.searchsorted([patch.row, patch.row + len(patch.radius)])
        for i in range(a, b):
            y = levels[i] - patch.row
            radius = patch.radius[y]
            x = np.flatnonzero(radius)
            if x.size:
                if x[-1] > 65535:
                    raise ValueError("Chart too wide")
                points = np.empty((len(x), 5), "<u2")
                points[:, 0] = j
                points[:, 1] = y
                points[:, 2] = x
                points[:, 3] = (x + patch.column) % grid["angles"]
                points[:, 4] = radius[x]
                sections[i].append(points)
    count = 0
    size = 0
    for i, parts in enumerate(sections):
        points = np.concatenate(parts) if parts else np.empty((0, 5), "<u2")
        size = max(size, int(points[:, 4].max(initial=0)))
        count += len(points)
        save(
            out / f"{code}-{i}.js",
            {"kind": "plane", "code": code, "index": i, "points": pack(points)},
        )
    return {
        "grid": grid,
        "levels": levels.tolist(),
        "radius": size / 8,
        "plotted": count,
    }


def texture(root, code, out):
    with np.load(root / (code + ".npz")) as f:
        a = f["slab"]
        pos = f["xyz"].astype("<f4")
        mask = f["valid"]
        shift, stats = evaluate(a, mask)
        label = {k: int(f[k]) for k in ("chart", "row", "column")}
    ink = np.load(root / (code + "-ink.npy"))
    if ink.shape != mask.shape or not np.isfinite(ink).all():
        raise ValueError("Invalid ink field")
    score = np.rint(np.clip(ink, 0, 1) * 65535).astype("<u2")
    save(
        out / (code + ".js"),
        {
            "kind": "field",
            "code": code,
            "xy": pack(pos),
            "ct": pack(a),
            "ink": pack(score),
            "shift": pack(shift.astype("<f4")),
            "side": len(mask),
        },
    )
    return dict(
        **label,
        **stats,
        score_min=float(ink[mask].min()),
        score_max=float(ink[mask].max()),
    )


def turn_profiles(folder, scroll, source, refined):
    """Keep missing, input, first- and second-pass support separate on all turns."""
    import tifffile

    _, _, _, numbers = SCROLLS[scroll]
    for i in numbers:
        name = f"{scroll}_t{i:03}"
        added = tifffile.imread(refined / name / "growth.tif")
        valid = tifffile.imread(source / name / "z.tif") > 0
        mark = tifffile.imread(source / name / "mark.tif")
        if (added[valid] > 0).any() or added.max() > 2 or mark.max() > 4:
            raise ValueError("Support mismatch")
        labels = np.where(valid, np.maximum(mark, 1), np.where(added > 0, added + 4, 0))
        save(
            folder / (name + ".js"),
            {
                "kind": "turn",
                "name": name,
                "width": labels.shape[1],
                "height": len(labels),
                "labels": pack(labels.astype("u1")),
                "counts": np.bincount(labels.ravel(), minlength=7).tolist(),
            },
        )


def build(code, scan, panels, root, folder):
    summary = survey(code, scan, panels)
    planes = slices(scan, code, folder)
    profile = texture(root, code, folder)
    record = dict(code=code, summary=summary, profile=profile, **planes)
    (folder / (code + ".json")).write_text(json.dumps(record, allow_nan=False))
    return record


def render(out, records, margins):
    text = Path(__file__).with_name("atlas.html").read_text(encoding="utf-8")
    text = text.replace("/*SCANS*/", json.dumps(records, allow_nan=False))
    text = text.replace("/*TURNS*/", json.dumps(margins, allow_nan=False))
    (out / "index.html").write_text(text, encoding="utf-8")


def finish(out):
    assets = out / "assets"
    records = [json.loads((assets / (code + ".json")).read_bytes()) for code in SCANS]
    with (Path(__file__).parent / "results/rim-cuts.csv").open() as f:
        stats = {
            (r["scroll"], r["stage"]): float(r["median_um"]) for r in csv.DictReader(f)
        }
    margins = [
        {
            "name": name,
            "start": v[3].start,
            "end": v[3].stop - 1,
            "first": stats[name, "1"],
            "second": stats[name, "2"],
        }
        for name, v in SCROLLS.items()
    ]
    render(out, records, margins)
    table(
        out / "scans.csv",
        [
            dict(**r["summary"], sections=len(r["levels"]), points=r["plotted"])
            for r in records
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument(
        "scan_root", type=Path, help="Contains scan-CODE and out-CODE folders"
    )
    p.add_argument("inputs", type=Path, help="Parent of one input folder per scroll")
    p.add_argument("refined", type=Path, help="Parent of one refined folder per scroll")
    a = p.parse_args()
    out = a.out / "assets"
    out.mkdir(parents=True, exist_ok=False)
    for code in SCANS:
        build(
            code,
            a.scan_root / ("scan-" + code),
            a.scan_root / ("out-" + code),
            a.samples,
            out,
        )
    for name in SCROLLS:
        turn_profiles(out, name, a.inputs / name, a.refined / name)
    finish(a.out)
