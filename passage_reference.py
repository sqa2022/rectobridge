"""Measure crossings when the original winding order is supplied."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from passage_edges import boundary
from passage_input import sheets


def direct(a, b):
    """Pair exposed edges whose midpoints coincide within 0.18 grid steps."""
    ia, ib = np.flatnonzero(a.exposed), np.flatnonzero(b.exposed)
    if not len(ia) or not len(ib):
        return np.empty((0, 4), int)
    source = a.center[ia] + a.along[ia] / 2
    target = b.center[ib] - b.along[ib] / 2
    d, j = cKDTree(target).query(source)
    mask = d < 0.18
    return np.column_stack((a.rc[ia[mask]], b.rc[ib[j[mask]]]))


def winding(a, b):
    from windingjoin.geometry import Grid, match

    def grid(s):
        xyz = (s.xyz[:, ::-1] / s.voxel).astype(np.float32)
        ok = (xyz > 0).all(-1)
        xyz[~ok] = np.nan
        return Grid(s.name, xyz, ok, s.pitch / s.voxel, (1, -1), s.pitch)

    # Winding Join puts the outer winding on the left and reverses columns.
    anchors = match(grid(b), grid(a))
    coords = anchors[:, :4].copy()
    coords[:, 1] = a.xyz.shape[1] - 1 - coords[:, 1]
    coords[:, 3] = b.xyz.shape[1] - 1 - coords[:, 3]
    return np.floor(coords).astype(np.int32)


def reference(surfaces, out, source):
    out.mkdir(exist_ok=False, parents=True)
    step = 1 if source == "sheetwalk" else -1
    names = {}
    links = []
    live = {}
    for s in surfaces:
        i = int(s.name[1:])
        names[i] = s.name
        live[i] = s if source == "sheetwalk" else boundary(s)
        for k in (i, i - step):
            other = k + step
            if k not in live or other not in live:
                continue
            a, b = live[k], live[other]
            coords = winding(a, b) if source == "sheetwalk" else direct(a.end, b.start)
            if not len(coords):
                continue
            filename = f"seam-{len(links):03d}.npy"
            np.save(out / filename, coords)
            links.append({"left": a.name, "right": b.name, "coords": filename})
        for j in (i, i - 1, i + 1):
            if j in live and j - 1 in names and j + 1 in names:
                del live[j]
    record = {"maps": list(names.values()), "links": links}
    (out / "strip.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("sheetwalk", "turnlinks"))
    p.add_argument("scan")
    p.add_argument("unit", type=float)
    p.add_argument("out", type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    args = p.parse_args()
    reference(sheets(args.archives, args.scan, args.unit / 1000), args.out, args.method)
