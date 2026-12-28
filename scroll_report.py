"""Compare like-for-like surfaces and audit the reading desk."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from faults import evaluate
from mates import table
from radial_audit import Distances, points, refs
from ribbon_overlap import meshes
from rim import SCROLLS
from scroll_desk import pages


def contacts(cuts, base, fitted):
    """Keep changes of owner distinct from changes of geometric coverage."""
    for j, (left, right) in enumerate(itertools.pairwise(cuts)):
        sl = slice(left, right)
        for r in (1, 2, 3, 6):
            a, b = base["dist"][sl] <= r * r, fitted["dist"][sl] <= r * r
            shift = np.abs(base["nearest"][sl] - fitted["nearest"][sl])
            yield {
                "winding": 23 + j,
                "radius": r,
                "samples": len(a),
                "VOLUTA": int(a.sum()),
                "contact": int(b.sum()),
                "new": int((~a & b).sum()),
                "lost": int((a & ~b).sum()),
                "nearest_changed": int((a & b & (shift > 0)).sum()),
                "shift_above_one": int((a & b & (shift > 1)).sum()),
            }


def measure(library, folder, original, contact, second):
    pts, cuts = points(refs(folder))
    scores = []
    with Distances(library, pts, limit=6) as idx:
        for root in (original, contact):
            idx.reset()
            for i, g in meshes(root, second):
                idx.update(g, i)
            scores.append({"dist": idx.d2, "nearest": idx.nearest})
    return list(contacts(cuts, *scores))


def faults(rows):
    for sc in SCROLLS:
        group = [r for r in rows if r["scroll"] == sc]
        if not group:
            continue
        unique = {int(r["turn"]): r for r in group}
        record = {"scroll": sc, "defects": len(group), "turns": len(unique)}
        for k in ("published", "mark", "alert", "near_mark", "near_alert"):
            record[k] = sum(int(r[k]) for r in group)
        record["extra"] = sum(int(r["alert"]) > int(r["mark"]) for r in group)
        record["missed"] = sum(int(r["alert"]) < int(r["mark"]) for r in group)
        for k in ("sites", "budget", "near_mark_sites", "near_alert_sites"):
            record[k] = sum(int(r[k]) for r in unique.values())
        yield record


def inventory(records):
    for sc in SCROLLS:
        for main in (True, False):
            rows = [
                r for r in records if r["scroll"] == sc and (r["layer"] == "a") == main
            ]
            record = {
                "scroll": sc,
                "layer": "primary" if main else "secondary",
                "maps": len(rows),
            }
            for key in ("original", "marked", "growth"):
                record[key] = sum(r[key] for r in rows)
            for key in ("input_cm2", "output_cm2"):
                record[key] = round(sum(float(r[key]) for r in rows), 3)
            yield record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("library", "folder", "source", "contact", "extra", "desk", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--smooth", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    table(a.out / "desk-layers.csv", list(inventory(pages(a.desk))))
    table(
        a.out / "desk-defects.csv",
        list(
            faults(
                [
                    r
                    for sc in SCROLLS
                    if sc != "PHercParis4"
                    for r in evaluate(a.source / sc, sc, a.extra / sc / "by_lot.csv")
                ]
            )
        ),
    )
    table(
        a.out / "desk-contact.csv",
        measure(
            a.library,
            a.folder,
            a.source / "PHerc0139",
            a.contact,
            a.extra / "second_layers",
        ),
    )
    if a.smooth:
        scores = measure(
            a.library,
            a.folder,
            a.source / "PHerc0139",
            a.smooth,
            a.extra / "second_layers",
        )
        for row in scores:
            row["smooth"] = row.pop("contact")
        table(a.out / "desk-smooth.csv", scores)
