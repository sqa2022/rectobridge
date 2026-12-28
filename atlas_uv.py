"""Flatten every connected angular chart in an unseeded scan, preserving its identity."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from helix_flat import distortions, flatten, metric, monotone, summary
from mates import table
from radial import sheets


def coordinates(p, grid, step=8):
    """Use the constrained solution if injective, else the integrated median pitch."""
    try:
        uv, margin = flatten(p, step, grid)
        return uv, margin, True
    except ValueError as exc:
        if "monotonicity" not in str(exc):
            raise
    a, _, b = metric(p, step, grid)
    x = np.r_[0, np.cumsum(np.median(a, axis=0))]
    y = np.r_[0, np.cumsum(np.median(b, axis=1))]
    uv = np.stack(np.meshgrid(x, y))
    margin = monotone(uv)
    if margin <= 0:
        raise ValueError("No monotone parameterization")
    return uv * step, margin, False


def run(folder, check=12):
    with (folder / "order.csv").open() as f:
        offsets = list(csv.DictReader(f))
    dest = folder / "atlas.zip"
    rows = []
    step = 8
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=3) as out:
        for j, (g, m, p) in enumerate(sheets(folder / "linked.zip", allow_strips=True)):
            assert int(offsets[j]["chart"]) == j
            uv, margin, fitted = coordinates(p, g, step)
            name = m["name"] + ".f64"
            out.writestr(name, uv.astype("<f8").tobytes())
            rows.append(
                {
                    "index": j,
                    "file": name,
                    "offset": int(offsets[j]["offset"]),
                    "area": m["cm2"],
                    "height": uv.shape[1],
                    "width": uv.shape[2],
                    "fitted": int(fitted),
                    "margin": margin,
                }
            )
            if j % 2000 == 0:
                print(j, flush=True)
        if len(rows) != len(offsets):
            raise ValueError("Mismatched chart IDs")
        out.writestr(
            "atlas.json",
            json.dumps({"step": step, "order": "XY", "channels": 2, "charts": rows}),
        )
    checks = []
    with ZipFile(dest) as z:
        if z.testzip():
            raise OSError("Atlas CRC error")
        for j, (g, m, p) in enumerate(sheets(folder / "linked.zip", allow_strips=True)):
            if j >= check:
                break
            r = rows[j]
            uv = np.frombuffer(z.read(r["file"]), "<f8").reshape(
                2, r["height"], r["width"]
            )
            base, flat = distortions(p, uv, step, g)
            checks.append(
                dict(
                    chart=j,
                    area=m["cm2"],
                    triangles=len(flat),
                    base=float(np.median(base)),
                    **summary(flat),
                )
            )
    table(folder / "flat.csv", checks)
    data = {
        "maps": len(rows),
        "fitted": sum(r["fitted"] for r in rows),
        "area": sum(r["area"] for r in rows),
        "min_margin": min(r["margin"] for r in rows),
        "checked": len(checks),
        "triangles": sum(r["triangles"] for r in checks),
        "within10": sum(r["within10"] for r in checks),
    }
    table(folder / "atlas.csv", [data])
    print(data, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
