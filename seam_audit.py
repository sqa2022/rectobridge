"""Inspect both sides of a seam against every registered PHerc0139 winding."""

import argparse
import csv
from pathlib import Path

import numpy as np

from mates import table
from radial_audit import Distances, refs
from reach import ROOT, TARGET, extend, plan, strips
from reach_check import additions, edges


def crossings(archive):
    anchors = list(strips(ROOT / "radial-scan.zip", ROOT / "roll-strips.csv"))
    donors, _ = plan(anchors, archive)
    for i, base in enumerate(anchors):
        parts = [p for _, _, p in sorted(donors[i], reverse=True)]
        full = extend(base, parts)
        old, new = additions(base, full)
        for a, b in edges(old, new, full.xyz(TARGET)):
            yield np.full(len(a), i), a, b


def evidence(squared):
    """Compare nearest IDs and the sets of plausible IDs at each tolerance."""
    if squared.ndim != 3 or squared.shape[1] != 2 or not squared.shape[2]:
        raise ValueError("Expected edges by endpoints by windings")
    if np.isnan(squared).any() or np.any(squared < 0):
        raise ValueError("Invalid squared distance")
    close = squared <= 9
    eligible = close.any(axis=2).all(axis=1)
    ambiguous = (close.sum(axis=2) > 1).any(axis=1)
    ids = squared.argmin(axis=2)
    changed = eligible & (ids[:, 0] != ids[:, 1])
    # Minimum threshold at which one reference supports both endpoints.
    bridge = squared.max(axis=1).min(axis=1)
    return {
        "eligible": eligible,
        "same": eligible & ~changed,
        "changed": changed,
        "multiple": changed & ambiguous,
        "shared3": changed & (bridge <= 9),
        "shared6_only": changed & (bridge > 9) & (bridge <= 36),
        "apart6": changed & (bridge > 36),
    }


def inspect(archive, folder, library, report=None):
    strip, left, right = map(np.concatenate, zip(*crossings(archive), strict=True))
    points = np.stack([left, right], axis=1)
    columns, names = [], []
    with Distances(library, points.reshape(-1, 3), limit=8) as index:
        for name, mesh in refs(folder):
            index.reset()
            index.update(mesh, name)
            names.append(name)
            columns.append(index.d2.reshape(-1, 2))
    values = np.stack(columns, axis=-1)
    flags = evidence(values)
    if report is not None:
        review(report, strip, points, names, values, flags)
    bins = (right[:, 2] // 768).astype(int)
    for key in np.unique(bins):
        group = bins == key
        yield {
            "start_z": int(key * 768),
            "edges": int(group.sum()),
            **{k: int(mask[group].sum()) for k, mask in flags.items()},
        }


def review(path, strip, points, names, values, flags):
    """Write scan-local evidence in decreasing order of separation."""
    severity = values.max(axis=1).min(axis=1)
    with path.open("x", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(
            [
                "strip",
                "case",
                "old_id",
                "new_id",
                "old_x",
                "old_y",
                "old_z",
                "new_x",
                "new_y",
                "new_z",
                "shared_radius",
            ]
        )
        for i in np.argsort(-severity, kind="stable"):
            if not flags["changed"][i]:
                continue
            category = next(
                c for c in ("apart6", "shared6_only", "shared3") if flags[c][i]
            )
            radius = np.sqrt(severity[i])
            near = [names[j] for j in values[i].argmin(axis=1)]
            writer.writerow(
                [
                    int(strip[i]),
                    category,
                    *near,
                    *points[i].ravel(),
                    round(float(radius), 4) if np.isfinite(radius) else ">8",
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "refs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument(
        "--review", type=Path, help="Local CSV of every change in nearest ID"
    )
    opt = parser.parse_args()
    data = list(inspect(opt.archive, opt.refs, opt.library, opt.review))
    table(opt.output, data)
    print({key: sum(row[key] for row in data) for key in data[0] if key != "start_z"})
