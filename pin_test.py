"""Measure sparse guidance. Never include supplied coordinates in the scored area."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt

from anchors import correct, drape, lattice, suggest
from corpus import native
from field import SCAN
from head_to_head import cases, source, write_table
from march import load
from prepare import Volume
from repair import read_mesh, write_mesh


def simulate(upstream, work, cache):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(upstream.resolve()))
    from surfnet.eval.score import summary
    from surfnet.eval.score_gpu import score_surface

    weights = load()
    for path, scroll in cases(upstream):
        store = work / path.name
        g, meta = read_mesh(store / "trace.tifxyz", native=False)
        spec = json.loads((path / "case.json").read_bytes())
        with np.load(path / "arrays.npz") as d:
            k, s, p, v, n = (d[i] for i in ("K", "S", "P", "V", "N"))
        pins = suggest(k, s, 12)
        holdout = s & ~pins
        fitted = correct(source(scroll, cache), g, k, s, pins, p[pins], weights)
        write_mesh(store / "guided.tifxyz", fitted, meta, scale=meta["scale"][0])
        np.testing.assert_array_equal(fitted[k], g[k])
        np.testing.assert_array_equal(fitted[pins], p[pins])
        for method, q in (("free", g), ("guided", fitted)):
            results = score_surface(
                p.astype("f8"),
                n.astype("f8"),
                v,
                k | s,
                holdout,
                q.astype("f8"),
                q[..., 2] > 0,
                device="cpu",
                chunk=1200,
            )
            stats = summary(results, holdout, spec["spacing_vox"])
            np.savez_compressed(
                store / (method + ".npz"),
                error=results["error"],
                covered=results["covered"],
                pins=pins,
            )
            print(path.name, method, stats["score"], stats["wrong_sheet"], flush=True)
            yield {
                "case": spec["name"],
                "method": method,
                "excluded": int(pins.sum()),
                **stats,
            }


def fields(shards):
    # One maximum-inscribed square per eligible PHerc0800 sheet in the gallery.
    for name, g, _ in native(shards):
        dist = distance_transform_cdt(np.pad(g[..., 2] > 0, 1))[1:-1, 1:-1]
        if dist.max() >= 97:
            y, x = np.unravel_index(dist.argmax(), dist.shape)
            yield name, g[y - 96 : y + 97, x - 96 : x + 97].copy()


def sparse(shards, cache, out):
    ct = Volume(SCAN, "PHerc0800", cache)
    weights = load()
    for key, xyz in fields(shards):
        pins = xyz[::32, ::32].copy()
        first, fixed = lattice(pins, 32)
        fitted = drape(ct, first, fixed, weights)
        np.testing.assert_array_equal(fitted[fixed], xyz[fixed])
        np.savez_compressed(
            out / (key + ".npz"), pins=pins, spline=first, drape=fitted, reference=xyz
        )
        for method, q in (("spline", first), ("drape", fitted)):
            d = np.linalg.norm(xyz[~fixed] - q[~fixed], axis=-1)
            print(key, method, d.mean(), (d > 5).mean(), flush=True)
            yield {
                "id": key,
                "method": method,
                "count": len(d),
                "distance": float(d.mean()),
                "within2": float((d <= 2).mean()),
                "over5": float((d > 5).mean()),
                "p95": float(np.quantile(d, 0.95)),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("simulate", "sparse"))
    p.add_argument("data", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    if a.mode == "simulate":
        rows = list(simulate(a.data, a.work, a.cache))
    else:
        rows = list(sparse(a.data, a.cache, a.work))
    write_table(a.work / (a.mode + ".csv"), rows)


if __name__ == "__main__":
    main()
