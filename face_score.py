"""Assess writing-face localization and ink scores on registered PHerc1667 cubes."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from face import inner_face
from slab import STEP


def nearest(charts, points):
    """Find a complete projected grid cell and return its axial intercept.

    Only used to measure generated sheets at registered test locations.
    """
    distance = np.full(len(points), np.inf)
    hit = np.array(points, dtype=float)
    for chart in charts:
        axis = chart.axis
        ij = [
            points[:, 2] / STEP - chart.row,
            points[:, 1 - axis] / STEP - chart.column,
        ]
        depth = map_coordinates(chart.depth, ij, order=1, output=np.float64)
        support = map_coordinates((chart.depth > 0).astype(float), ij, order=1)
        delta = np.abs(depth - points[:, axis])
        take = (support > 0.99999) & (delta < distance)
        distance[take] = delta[take]
        hit[take] = points[take]
        hit[take, axis] = depth[take]
    return hit, distance


def passes(volume, initial, center, pitch):
    yield "ridge", initial
    for name, fixed in [("fixed", True), ("face", False)]:
        yield name, [inner_face(c, volume, pitch, center, fixed=fixed) for c in initial]


def measure(volume, initial, center, pitch, xyz, labels, read=None):
    from stroke_test import comparison, score_tile

    projections = {}
    for name, sheets in passes(volume, initial, center, pitch):
        projections[name] = nearest(sheets, xyz)
    if read is not None:
        # Stack all query locations for one inference per orientation.
        queries = np.vstack([q[d <= 3, ::-1] for q, d in projections.values()])
        values = iter(score_tile(volume, queries, read))
    for name, (q, d) in projections.items():
        row = {f"within_{n}": int((d <= n).sum()) for n in (1, 2, 3, 6)}
        if read is not None:
            scores = np.full(len(labels), np.nan)
            keep = d <= 3
            scores[keep] = np.fromiter(values, dtype=float, count=int(keep.sum()))
            row.update(comparison(scores, labels))
        yield dict(method=name, sites=len(labels), **row)


def panels(source, selection, kernel, model, mode):
    from overlay import Overlay
    from stroke_test import paired_tiles

    from tissue import predict, prepare
    from tissue_score import charts

    pos, ink = selection["positions"], selection["ink"]
    reader = Overlay(source, mode)
    for key, idx in paired_tiles(pos, ink):
        block = reader.block(key).after
        prob = predict(model, prepare(block))
        items = charts(prob, block[::2, ::2, ::2] > 0, source.scan.microns, kernel)
        center = np.array([1670.0, 1670.0]) - 128 * np.array(key[:0:-1])
        yield key, block, items, center, pos[idx, ::-1] % 128, ink[idx]


def run(source, selection, kernel, model, read, out, mode="reach"):
    pitch = source.scan.microns
    with Path(out).open("x", newline="") as f:
        writer = None
        for key, block, items, center, xyz, labels in panels(
            source, selection, kernel, model, mode
        ):
            for record in measure(block, items, center, pitch, xyz, labels, read):
                row = dict(tile="-".join(map(str, key)), charts=len(items), **record)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    import torch
    from rescue import COARSE
    from source import Remote

    from point_cases import ROOT
    from radial import Kernels
    from tissue import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["core", "coherent", "reach"], default="reach"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    read = None
    torch.set_num_threads(6)
    if args.weights:
        import stos_model
        from stroke_test import detector, four_views

        read = four_views(detector(stos_model, args.weights))
    with np.load(args.selection) as selection:
        run(
            Remote(COARSE, args.cache, args.offline),
            selection,
            Kernels(args.library),
            load(ROOT / "tissue.npz"),
            read,
            args.out,
            args.mode,
        )
