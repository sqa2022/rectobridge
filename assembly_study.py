"""Evaluate multi-patch registration and replay the connected assemblies."""

import argparse
from pathlib import Path

import numpy as np

from assemble import best, write
from assembly import Contact, Layout, components, reference
from mates import records, table
from registration import Chart
from seam_test import ROOT, inputs, tail


def groups():
    shapes = {}
    links = []
    for _, row, c, d in inputs(ROOT / "seam-pairs.csv", ROOT / "seam-contacts.npz"):
        a, b = row["a"], row["b"]
        shapes[a], shapes[b] = d
        links.append(Contact(a, b, c))
    for ids, edges in components(links):
        if len(ids) > 2:
            yield {k: shapes[k] for k in ids}, edges


def compare(shapes, edges):
    seen = []
    hidden = []
    for e in edges:
        keep = tail(e.points(e.b), e.a + " " + e.b)
        seen.append(Contact(e.a, e.b, e.xy[keep]))
        hidden.append(Contact(e.a, e.b, e.xy[~keep]))
    root = reference(shapes, seen)
    tree = Layout(shapes, seen, root)
    tree.links = tree.tree
    layout = Layout(shapes, seen, root)

    def error(f):
        return np.concatenate([f(e) for e in hidden])

    yield "rigid_tree", error(tree.errors)
    yield "tree", error(tree.fit().errors)
    yield "global", error(layout.fit().errors)
    pair = []
    for train, test in zip(seen, hidden, strict=True):
        a, b = train.a, train.b
        chart = Chart(train.points(b), train.points(a), shapes[b])
        pair.append(np.linalg.norm(chart(test.points(b)) - test.points(a), axis=1))
    yield "pair_uv", np.concatenate(pair)


def evaluate(out):
    rows = []
    for i, (shapes, edges) in enumerate(groups()):
        for name, err in compare(shapes, edges):
            rows.append(
                {
                    "group": i,
                    "scroll": next(iter(shapes)).split("-")[0],
                    "nodes": len(shapes),
                    "links": len(edges),
                    "cycles": len(edges) - len(shapes) + 1,
                    "method": name,
                    "hidden": len(err),
                    "mean": err.mean(),
                    "within1": (err <= 1).mean(),
                    "over5": (err > 5).mean(),
                    "p95": np.percentile(err, 95),
                }
            )
    table(out, rows)
    for name in sorted({r["method"] for r in rows}):
        r = [u for u in rows if u["method"] == name]
        print(
            name,
            len(r),
            sum(u["hidden"] for u in r),
            *[np.mean([u[s] for u in r]) for s in ("mean", "within1", "over5", "p95")],
        )


def build(source, out, dest=None, select=None):
    jobs = [
        (i, shapes, edges)
        for i, (shapes, edges) in enumerate(groups())
        if not select or i in select
    ]
    wanted = set().union(*(s.keys() for _, s, _ in jobs))
    grids = {r["id"]: (r, g) for r, g in records(source, wanted)}
    if set(grids) != wanted:
        raise ValueError("Missing ATLAS grids")
    rows = []
    for i, shapes, edges in jobs:
        if len({grids[k][0]["scan"] for k in shapes}) != 1:
            raise ValueError("Mixed scans")
        data = {k: grids[k][1] for k in shapes}
        outgrid, owner, info = best(data, edges)
        checks = info["checks"]
        print(
            i,
            len(shapes),
            len(edges),
            checks["used"],
            checks["largest"],
            checks["vertices"],
            len(info["cycle_rejections"]),
            flush=True,
        )
        if dest and checks["used"] > 1:
            write(dest / f"group-{i:03d}.tifxyz", (outgrid, owner, info))
        rows.append(
            dict(
                group=i,
                scroll=next(iter(shapes)).split("-")[0],
                links=len(edges),
                ignored=len(info["cycle_rejections"]),
                spacing=info["spacing"],
                local=info["local"],
                **checks,
                sources=" ".join(info["sources"]),
                remaining=" ".join(info["rejected"]),
            )
        )
    table(out, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--select", nargs="+", type=int)
    a = cli.parse_args()
    if a.source:
        build(a.source, a.out, a.export, a.select)
    else:
        evaluate(a.out)
