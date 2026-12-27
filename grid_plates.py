"""Use the same locations and the same CT slices as the first four-winding study."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from head_to_head import source
from repair import read_mesh
from turn_book import encode, plate
from turn_render import CENTRES, NAMES, local, meshes
from turn_test import TURNS


def package(scratch, table, out):
    with table.open(newline="") as f:
        rows = {
            (int(r["turn"]), r["method"]): {
                "cm2": float(r["cm2"]),
                "mean": float(r["mean"]),
            }
            for r in csv.DictReader(f)
        }
    entries = []
    atlas = []
    for name in TURNS:
        i = int(name[-3:])
        entries.extend([rows[i, "phase"], rows[i, "learned"]])
        with np.load(scratch / name / "detail.npz") as d:
            atlas.append(
                {
                    "label": name[-4:].upper(),
                    "error": [r["mean"] for r in entries[-2:]],
                    "lo": d["lo"].tolist(),
                    "image": [encode(tex) for tex in d["textures"]],
                    "cuts": [encode(c, "png") for c in d["cuts"]],
                    "lines": [
                        [d[f"{k}{j}"].tolist() for j in range(len(d["cuts"]))]
                        for k in NAMES
                    ],
                    "correlation": d["correlations"].tolist(),
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    plate(
        scratch,
        out,
        entries,
        ("Phase fit", "Learned slopes", "Reference trace"),
        "native-xy.png",
    )
    template = Path(__file__).with_name("grid_view.html").read_text(encoding="utf8")
    packed = template.replace("__ATLAS__", json.dumps(atlas, separators=(",", ":")))
    (out / "native-xy.html").write_text(packed, encoding="utf8")


def render(ct, refs, phase, grids, scratch, table, out):
    for name, center in zip(TURNS, CENTRES, strict=True):
        fields, common, _ = meshes(refs, phase, name)
        q, _ = read_mesh(grids / name[-4:] / "fit.tifxyz", native=False)
        folder = scratch / name
        folder.mkdir(exist_ok=True, parents=True)
        local(ct, [fields[1], q, fields[2]], common, center, folder)
    package(scratch, table, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("phase", "grids", "scratch", "table", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    args = p.parse_args()
    render(
        source("PHerc0139", args.cache),
        args.refs,
        args.phase,
        args.grids,
        args.scratch,
        args.table,
        args.out,
    )
