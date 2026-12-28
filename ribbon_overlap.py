"""PHerc0139 W023–059. Compare each method, including all VOLUTA second layers."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from mates import table
from radial import Patch
from radial_audit import Distances, points, refs
from ribbon import turns
from turn_test import reference


def meshes(root, second):
    for t in range(1, 119):
        name = f"PHerc0139_t{t:03}"
        yield t, reference(root, name)
    layers = sorted(second.glob("PHerc0139_t*/z.tif"))
    if len(layers) != 209:
        raise ValueError("Expected 209 secondary layers")
    for filename in layers:
        name = filename.parent.name
        yield int(name.split("_t")[1][:3]), reference(second, name)


def sheets(path, original=False):
    edge = None
    for g, t, r, added in turns(path):
        if original:
            r = np.where(added, 0, r)
        x = t * g.angles
        if edge is not None:
            r = np.column_stack((edge, r))
            x -= 1
        edge = r[:, -1].copy()
        for i in range(0, r.shape[1] - 1, 192):
            yield t, Patch(0, x + i, r[:, i : i + 193]).xyz(g)


def evaluate(library, folder, source, anchored, second, ribbon, out):
    p, cuts = points(refs(folder))
    names = ["VOLUTA", "Anchored", "joined", "repaired"]
    inputs = [
        meshes(source, second),
        meshes(anchored, second),
        sheets(ribbon, True),
        sheets(ribbon),
    ]
    scores = []
    with Distances(library, p, limit=6) as index:
        for key, items in zip(names, inputs, strict=True):
            index.reset()
            for i, g in items:
                index.update(g, i)
            scores.append(index.d2.copy())
            print(key, np.count_nonzero(index.d2 <= 9), flush=True)
    # A union answers whether paper is available nearby. It does not assign a winding.
    scores.append(np.minimum(scores[1], scores[3]))
    names.append("union")
    rows = []
    for j, (a, b) in enumerate(itertools.pairwise(cuts)):
        for radius in [1, 2, 3, 6]:
            hits = [v[a:b] <= radius**2 for v in scores]
            row = {"winding": 23 + j, "radius": radius, "samples": b - a}
            row.update({k: int(v.sum()) for k, v in zip(names, hits, strict=True)})
            row["lost"] = int((hits[0] & ~hits[-1]).sum())
            row["gained"] = int((~hits[0] & hits[-1]).sum())
            rows.append(row)
    table(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("library", "folder", "source", "anchored", "second", "ribbon", "out"):
        parser.add_argument(f, type=Path)
    evaluate(**vars(parser.parse_args()))
