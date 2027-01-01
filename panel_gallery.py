"""Build a portable overview of the CT and page coordinates of each panel."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from helix_flat import expand
from winding_panel import read


def sample(path):
    grid, panel, uv, info = read(path)
    y, x = np.nonzero(panel.radius)
    subset = np.random.default_rng(139).choice(
        len(y), min(16000, len(y)), replace=False
    )
    y, x = y[subset], x[subset]
    points = panel.xyz(grid)[y, x]
    paper = expand(uv, info["step"], y, x).T
    coords = np.hstack((points, paper))
    low, high = coords.min(0), coords.max(0)
    scale = (high - low).clip(1) / 65535
    packed = np.rint((coords - low) / scale).clip(0, 65535).astype("<u2")
    if abs(packed * scale + low - coords).max() > 0.5:
        raise ValueError("Position error exceeds half a voxel")
    return {
        "name": info["scan"],
        "id": info["volume"],
        "area": info["cm2"],
        "count": info["vertices"],
        "um": grid.voxel_um,
        "origin": low.tolist(),
        "scale": scale.tolist(),
        "points": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def build(folder, out):
    rows = [sample(p) for p in sorted(folder.glob("PHerc*.zip"))]
    if not rows:
        raise ValueError("No panel archives")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    out.write_text(
        page.replace("/*PANELS*/", json.dumps(rows, separators=(",", ":"))),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.panels, args.output)
