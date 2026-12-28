"""Build a local, offline slice review. Keep the rendered data private."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from face import inner_face
from face_score import nearest, panels
from slab import STEP


def section(sheets, z):
    """Intersect chart grid edges with one axial plane. Never span a gap."""
    segments = []
    for sheet in sheets:
        f = z / STEP - sheet.row
        if not 0 <= f < len(sheet.depth) - 1:
            continue
        i = int(f)
        a, b = sheet.depth[i : i + 2]
        valid = (a > 0) & (b > 0)
        depths = a + (f - i) * (b - a)
        columns = (np.arange(len(a)) + sheet.column) * STEP
        path = np.column_stack((depths, columns))
        if sheet.axis == 1:
            path = path[:, ::-1]
        for j in np.flatnonzero(valid[1:] & valid[:-1]):
            segments.append(path[j : j + 2].round(3).tolist())
    return segments


def frame(key, volume, charts, center, xyz, ink, pitch):
    # Pick the plane with the most nearby labels, without using either score.
    z_all = np.arange(8, 117)
    trace = np.abs(xyz[:, 2] - z_all[:, None]) <= 1.5
    row = np.argmax(trace.sum(axis=1))
    z, keep = int(z_all[row]), trace[row]
    face = [inner_face(c, volume, pitch, center) for c in charts]
    return {
        "key": list(key),
        "z": z,
        "pixels": base64.b64encode(volume[z].tobytes()).decode("ascii"),
        "marks": np.column_stack((xyz[keep, :2], ink[keep]))
        .astype(float)
        .round(3)
        .tolist(),
        "lines": [section(cs, z) for cs in (charts, face)],
        "hits": [int((nearest(cs, xyz)[1] <= 3).sum()) for cs in (charts, face)],
        "n": len(xyz),
    }


def build(source, selection, kernel, model, out):
    cards = [
        frame(*data, source.scan.microns)
        for data in panels(source, selection, kernel, model, "reach")
    ]
    if not cards:
        raise ValueError("No paired locations")
    template = Path(__file__).with_name("face_view.html").read_text(encoding="utf8")
    with Path(out).open("x", encoding="utf8") as stream:
        stream.write(
            template.replace("__PANELS__", json.dumps(cards, separators=(",", ":")))
        )


if __name__ == "__main__":
    import torch
    from rescue import COARSE
    from source import Remote

    from point_cases import ROOT
    from radial import Kernels
    from tissue import load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    with np.load(args.selection) as data:
        build(
            Remote(COARSE, args.cache, offline=True),
            data,
            Kernels(args.library),
            load(ROOT / "tissue.npz"),
            args.out,
        )
