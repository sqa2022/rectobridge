"""Probe saved PHerc0139 bridges on the native M7 prediction and t2 triangles."""

import argparse
import json
from pathlib import Path

import numpy as np

from height_check import probes, summarize
from join_ply import layout
from join_roll import save_csv
from radial_audit import Distances, refs
from radial_scan import MANIFEST, blocks
from turn_test import reference


def bridges(folder, sources):
    for path in sorted(folder.glob("PHerc0139_t*.json")):
        names, seams, _ = layout(json.loads(path.read_text()))
        a = reference(sources, names[0])
        for u, v, rc in zip(names[:-1], names[1:], seams, strict=True):
            b = reference(sources, v)
            r, x, s, y = rc.T
            yield u, v, np.stack([a[r, x], b[s, y], b[s + 1, y], a[r + 1, x]], axis=1)
            a = b


def witnesses(groups, cache, windings, lib):
    xyz = np.concatenate([q for _, _, q in groups]).astype(float)
    mid = xyz.mean(1)
    normal = np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    mask = probes(mid, normal, cache, blocks(MANIFEST), 1)
    query = np.concatenate(
        [xyz, mid[:, None], (mid - 12 * normal)[:, None], (mid + 12 * normal)[:, None]],
        axis=1,
    )
    with Distances(lib, query.reshape(-1, 3), limit=8) as dist:
        for k, mesh in refs(windings):
            dist.update(mesh, k)
        near = dist.d2.reshape(-1, 7) <= 9
        ids = dist.nearest.reshape(-1, 7)
    together = near[:, :5].all(1) & (ids[:, :5] == ids[:, 0, None]).all(1)
    return mask, near, together


def sample(groups, cache, windings, lib):
    mask, near, together = witnesses(groups, cache, windings, lib)
    offset = 0
    for left, right, q in groups:
        sl = slice(offset, offset + len(q))
        tally = summarize(mask[:, sl])
        yield {
            "left": left,
            "right": right,
            "bridges": len(q),
            "available": tally["available"],
            "m7": tally["center"],
            "minus12": tally["inner"],
            "plus12": tally["outer"],
            "t2_mid": int(near[sl, 4].sum()),
            "t2_minus12": int(near[sl, 5].sum()),
            "t2_plus12": int(near[sl, 6].sum()),
            "t2_all_same": int(together[sl].sum()),
        }
        offset += len(q)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("strips", "sources", "m7", "windings", "library", "results"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    data = list(bridges(args.strips, args.sources))
    save_csv(args.results, list(sample(data, args.m7, args.windings, args.library)))
