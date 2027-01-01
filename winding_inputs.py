"""Prepare independent winding inputs for a fibre comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from passage_input import sheets
from repair import write_mesh
from rim import SCROLLS


def convert(archive, out):
    key = archive.name.removesuffix("_windings.zip").removesuffix("-windings.tar.xz")
    volume, um, *_ = SCROLLS[key.split("_")[0]]
    voxel = um / 1000
    out.mkdir(parents=True)
    names = []
    for sheet in sheets([archive], key, voxel):
        coords = sheet.meta.get("coordinates", sheet.meta)
        if coords.get("volume_uuid") != volume:
            raise ValueError("Unexpected CT volume")
        grid = sheet.xyz / voxel
        if not (grid[..., 2] > 0).any():
            continue
        grid[grid <= 0] = -1
        write_mesh(
            out / sheet.name,
            grid,
            {"volume_id": volume, "voxel_size": um},
            scale=voxel / sheet.pitch,
        )
        names.append((int(sheet.name[1:]), sheet.name))
    if not names:
        raise ValueError("No winding maps")
    with (out / "windings.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["turn", "folder"])
        writer.writerows(names)


def axis(path, out):
    data = np.loadtxt(path, skiprows=1, delimiter=",")
    points = [{"z": z, "y": y, "x": x} for z, y, x in data]
    out.write_text(json.dumps({"control_points": points}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--axis", action="store_true", help="Convert centre.csv to a control point file"
    )
    args = parser.parse_args()
    (axis if args.axis else convert)(args.input, args.out)
