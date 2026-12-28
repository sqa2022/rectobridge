"""Hide contact points along each proposed join and predict them from farther inside."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from join import boundaries
from mates import grids, table
from registration import Chart, OffsetChart, supported
from seam_build import measure
from seam_test import ROOT, inputs


def reserve(xyz, added, origin, targets):
    """Hold out the six-cell strip next to the retained boundary of the reference."""
    base = (xyz[:, :, 2] > 0) & ~added
    edge = np.concatenate([np.column_stack(q) for p, q in boundaries(added, base)])
    d, _ = cKDTree(edge - origin).query(targets)
    return d <= 6


def evaluate(folder):
    study = list(inputs(ROOT / "seam-pairs.csv", ROOT / "seam-contacts.npz"))
    for idx, meta, a, b in grids(folder, [item[1] for item in study]):
        i, _, c, shapes = study[idx]
        try:
            (xyz, mask, origin, _), _ = measure(a, b, c, collar=True)
        except ValueError:
            continue
        x, y = c[:, :2], c[:, 2:4]
        hold = reserve(xyz, mask, origin, y)
        stats = {"pair": i, "seen": int((~hold).sum()), "hidden": int(hold.sum())}
        for method, fit in (("lattice", Chart), ("offset", OffsetChart)):
            values = {"mean": "", "within1": "", "over5": ""}
            if hold.any() and supported(x[~hold]):
                model = fit(x[~hold], y[~hold], shapes[1])
                err = np.linalg.norm(model(x[hold]) - y[hold], axis=1)
                values = {
                    "mean": err.mean(),
                    "within1": (err <= 1).mean(),
                    "over5": (err > 5).mean(),
                }
            yield {**stats, "method": method, **values}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = sorted(evaluate(args.source), key=lambda r: r["pair"])
    table(args.out, result)
