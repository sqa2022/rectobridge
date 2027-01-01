"""Count persistent winding changes on the same intervals of hand-traced fibres."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from mates import table


def phase(rows, size):
    i, inner, outer, a, b = rows.T
    direction = np.sign(np.median(outer - inner))
    if not direction:
        raise ValueError("No dominant winding direction")
    w = np.full(size, np.nan)
    w[i.astype(int)] = direction * inner + a / (a + b)
    return w


def solve_phase(scorer, root, centre, points, unit):
    hits = scorer.nodes_tifxyz(f"{root}@2.4", scorer.Near(points), unit)
    xyz, normal, winding = (np.concatenate(q) for q in zip(*hits))
    rows, _ = scorer.between(centre, xyz, normal, winding, points)
    return phase(rows, len(points))


def cut(phase, theta, bounds):
    """Fit one azimuth cut on the primary map, then hold it fixed."""
    lines = []
    for sl in bounds:
        use = np.isfinite(phase[sl])
        if use.any():
            lines.append((phase[sl][use], theta[sl][use]))

    def count(angle, sign):
        hits = 0
        for w, t in lines:
            v = w - sign * np.floor((t - angle) / (2 * np.pi))
            hits += (np.abs(v - np.median(v)) < 0.25).sum()
        return hits

    candidates = ((a, s) for a in np.arange(-np.pi, np.pi, np.pi / 18) for s in (-1, 1))
    return max(candidates, key=lambda x: count(*x))


def windows(values, xyz):
    """Use three positions on each side. Do not bridge a break in the trace."""
    v = np.lib.stride_tricks.sliding_window_view(values, 6, axis=1)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    ok = (np.lib.stride_tricks.sliding_window_view(step, 5, axis=0) <= 32.01).all(1)
    ok &= np.isfinite(v).all(axis=(0, 2))
    a, b = v[:, ok, :3], v[:, ok, 3:]
    stable = (np.ptp(a, axis=2) < 0.35) & (np.ptp(b, axis=2) < 0.35)
    change = np.abs(np.median(a, axis=2) - np.median(b, axis=2))
    return stable & (change >= 0.75), np.flatnonzero(ok) + 2, step[2:-2][ok].sum()


def measure(centre, points, fibres, models, phases, locations):
    xyz = np.concatenate([x for _, x in fibres])
    theta = np.arctan2(
        points[:, 1] - np.interp(points[:, 2], centre[:, 0], centre[:, 2]),
        points[:, 0] - np.interp(points[:, 2], centre[:, 0], centre[:, 1]),
    )
    edges = np.cumsum([0] + [len(x) for _, x in fibres])
    bounds = [slice(i, j) for i, j in itertools.pairwise(edges)]
    for sl in bounds:
        theta[sl] = np.unwrap(theta[sl])
    angle, sign = cut(phases[0], theta, bounds)
    phases = phases - sign * np.floor((theta - angle) / (2 * np.pi))
    totals = np.zeros(len(models), np.int64)
    positions = length = 0
    for number, sl in enumerate(bounds):
        hit, indices, distance = windows(phases[:, sl], xyz[sl])
        totals += hit.sum(1)
        positions += len(indices)
        length += distance * 2.399e-6
        for j in np.flatnonzero(hit.any(0)):
            pos = int(indices[j])
            a, b = xyz[sl][pos : pos + 2]
            x, y, z = ((a + b) * 0.5).round(2)
            flags = {k: int(h) for k, h in zip(models, hit[:, j])}
            locations.append(dict(line=number, step=pos, x=x, y=y, z=z, **flags))
    if length <= 0:
        raise ValueError("No common intervals")
    for key, n in zip(models, totals):
        yield {
            "model": key,
            "fibres": len(fibres),
            "steps": positions,
            "metres": round(length, 6),
            "changes": int(n),
            "per_m": round(n / length, 4),
            "cut_deg": round(np.degrees(angle)),
            "sign": sign,
        }


def audit(scorer, fibres, axis, models, unit, locations, pooled=None):
    centre = axis[:, [0, 2, 1]] * scorer.SCAN / unit
    points = np.concatenate([x for _, x in fibres]) * scorer.SCAN / unit
    values = {
        k: solve_phase(scorer, root, centre, points, unit) for k, root in models.items()
    }
    if pooled is not None:
        from winding_phase import query

        rows, _ = query(scorer, pooled, centre, points, unit)
        values["pooled"] = phase(rows, len(points))
    return measure(
        centre, points, fibres, values, np.array(list(values.values())), locations
    )


if __name__ == "__main__":
    from spiralrepair import score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("axis", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("unit", type=float)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="+", help="name=folder, primary first")
    parser.add_argument("--only", type=Path)
    parser.add_argument("--pooled", type=Path)
    parser.add_argument("--locations", type=Path)
    args = parser.parse_args()
    keep = set(json.loads(args.only.read_bytes())) if args.only else None
    traces = score.fibres(args.db, args.start, args.end, keep)
    models = dict(t.split("=", 1) for t in args.models)
    locations = []
    table(
        args.out,
        list(
            audit(
                score,
                traces,
                score.umbilicus(args.axis),
                models,
                args.unit,
                locations,
                args.pooled,
            )
        ),
    )
    if args.locations and locations:
        table(args.locations, locations)
