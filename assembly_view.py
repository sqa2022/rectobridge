"""Build the offline surface and seam inspector from the two geometry studies."""

import argparse
import csv
import itertools
import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from radial import sheets
from roll import agreement, matches, merge, paths, rims

ROOT = Path(__file__).parent
DATA = ROOT / "results"


def image(a):
    buf = BytesIO()
    Image.fromarray(a.astype("uint8")).save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode()


def groups(folder):
    result = []
    for path in sorted(folder.glob("group-*.tifxyz")):
        info = json.loads((path / "assembly.json").read_bytes())
        owner = tifffile.imread(path / "source.tif")
        result.append({"name": path.stem, "info": info, "mask": image(owner)})
    return result


def rolls(archive, audit):
    items = list(sheets(archive))
    with audit.open() as f:
        notes = {(int(r["left"]), int(r["right"])): r for r in csv.DictReader(f)}
    links = list(matches(*rims(items, 0)))
    ends = {a.key: a.profile for a, b, n in links}
    starts = {b.key: b.profile for a, b, n in links}
    results = []
    from radial import area_cm2

    g = items[0][0]
    for seq in paths(links):
        for p, ids in merge(items, seq):
            cols = (
                np.arange(p.radius.shape[1]) + p.column
            ) // g.angles - p.column // g.angles
            owner = (cols + 1) * (p.radius > 0)
            seams = []
            for j, (a, b) in enumerate(itertools.pairwise(ids), 1):
                x = int(np.flatnonzero(cols == j)[0])
                v = p.radius[:, x - 1 : x + 1]
                ok = (v > 0).all(1)
                ok &= np.r_[False, ok[:-1]] | np.r_[ok[1:], False]
                r = p.row + np.flatnonzero(ok)
                u, w = ends[a], starts[b]
                assert agreement(u, w)[r].all()
                probes = np.column_stack(
                    [g.first_z + r * g.dz, u[r, 1], u[r, 0], w[r, 0], w[r, 1]]
                )
                seams.append({"x": x, "probes": probes.tolist(), "note": notes[a, b]})
            results.append(
                {
                    "ids": ids,
                    "area": round(area_cm2(p.xyz(g), g.voxel_um), 2),
                    "mask": image(owner),
                    "seams": seams,
                }
            )
    return sorted(results, key=lambda r: -r["area"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, default=DATA / "radial-scan.zip")
    p.add_argument("--seams", type=Path, default=DATA / "roll-seams.csv")
    args = p.parse_args()
    data = {"groups": groups(args.folder), "rolls": rolls(args.archive, args.seams)}
    template = (ROOT / "assembly_view.html").read_text("utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    with args.out.open("x", encoding="utf-8") as f:
        f.write(template.replace("__SURFACES__", payload))
