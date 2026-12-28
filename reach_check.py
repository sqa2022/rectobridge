"""Check old-to-new edges and added vertices, separately from the anchor geometry."""

import argparse
from pathlib import Path

import numpy as np

from height_check import probes, summarize
from mates import table
from radial_scan import MANIFEST, blocks
from reach import ROOT, TARGET, extend, plan, strips
from roll_check import nearest


def additions(p, q):
    """Place the native mask on the extended chart and verify every existing sample."""
    a, b = p.row - q.row, p.column - q.column
    h, w = p.radius.shape
    if a < 0 or b < 0 or a + h > len(q.radius) or b + w > q.radius.shape[1]:
        raise ValueError("Missing native extent")
    old = np.zeros_like(q.radius, bool)
    orig = p.radius > 0
    old[a : a + h, b : b + w] = orig
    if not np.array_equal(q.radius[old], p.radius[orig]):
        raise ValueError("Changed native vertex")
    return old, (q.radius > 0) & ~old


def edges(old, new, xyz):
    """Pair the endpoints of every horizontal or vertical crossing once."""
    for axis in (0, 1):
        a = np.swapaxes(old, 0, axis)
        b = np.swapaxes(new, 0, axis)
        vertices = np.swapaxes(xyz, 0, axis)
        for direction in (1, -1):
            src = a[::direction][:-1] & b[::direction][1:]
            v = vertices[::direction]
            if src.any():
                yield v[:-1][src], v[1:][src]


def collect(anchors, donors, smooth):
    new_points, pairs = [], []
    for i, p in enumerate(anchors):
        available = [s for _, _, s in sorted(donors[i], reverse=True)]
        q = extend(p, available, smooth)
        old, new = additions(p, q)
        xyz = q.xyz(TARGET)
        if new.any():
            new_points.append(xyz[new])
            pairs.extend(edges(old, new, xyz))
    if not pairs:
        raise ValueError("No extensions")
    left, right = map(np.vstack, zip(*pairs, strict=True))
    return np.vstack(new_points), left, right


def audit(archive, native, refs, library, mode):
    anchors = list(strips(ROOT / "radial-scan.zip", ROOT / "roll-strips.csv"))
    donors, _ = plan(anchors, archive, mode == "strict")
    pts, a, b = collect(anchors, donors, mode == "smooth")
    source = blocks(MANIFEST)
    # Group by the new endpoint so that cross-slab edges remain in the audit.
    bins = pts[:, 2] // 768
    groups = b[:, 2] // 768
    for k in np.unique(bins):
        v = pts[bins == k]
        unit = v.astype(float) - [TARGET.cx, TARGET.cy, 0]
        unit[:, 2] = 0
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        mask = summarize(probes(v, unit, native, source, 1))
        u, w = a[groups == k], b[groups == k]
        d, ids = nearest(np.vstack([v, u, w]), library, refs)
        near = d[: len(v)]
        ok = (d[len(v) :].reshape(2, -1) <= 9).all(0)
        same = ids[len(v) : len(v) + len(u)] == ids[len(v) + len(u) :]
        result = {
            "start_z": int(k * 768),
            "new": len(v),
            **mask,
            "near3": int((near <= 9).sum()),
            "near6": int((near <= 36).sum()),
            "edges": len(u),
            "both3": int(ok.sum()),
            "same3": int((ok & same).sum()),
        }
        print(result, flush=True)
        yield result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "native", "refs", "output"]:
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--mode", choices=("smooth", "local", "strict"), default="smooth")
    args = cli.parse_args()
    table(
        args.output,
        list(audit(args.archive, args.native, args.refs, args.library, args.mode)),
    )
