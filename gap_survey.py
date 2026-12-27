"""Look for skipped sheets between consecutive t2 registrations on PHerc0139."""

import argparse
from pathlib import Path

import numpy as np
import torch

from brackets import coordinates, profile
from head_to_head import write_table
from infill import WEIGHTS, inputs, load, local_fit
from infill_study import file, fold
from layers import download
from ripple import SIDE, Surface
from variable import export


def omit(rays, block):
    """Omit entire profiles touching an unavailable m7 block, including their margins."""
    import between

    exclude = np.zeros(len(rays.width), bool)
    lower = np.array(block[::-1]) * SIDE
    # A line can touch a cube only if their axis-aligned bounds overlap.
    x = rays.origin - 4 * rays.direction
    y = rays.origin + (4 + rays.width[:, None]) * rays.direction
    nearby = (
        (np.maximum(x, y) >= lower - 0.5) & (np.minimum(x, y) < lower + SIDE)
    ).all(1)
    for i in np.flatnonzero(nearby):
        d = np.arange(-4, int(rays.width[i]) + 5)
        pts = rays.origin[i] + d[:, None] * rays.direction[i]
        exclude[i] = (
            (np.rint(pts).astype(int) // SIDE == np.array(block[::-1])).all(1).any()
        )
    ok = ~exclude
    mask = rays.mask.copy()
    mask[rays.mask] = ok
    return between.Rays(rays.origin[ok], rays.direction[ok], rays.width[ok], mask)


class CachedVolume(Surface):
    """Refuse to read beyond a prepared local cache."""

    def __init__(self, cache):
        if not (cache / ".zarray").is_file() or not (cache / "origin.txt").is_file():
            raise FileNotFoundError("Prepare the m7 cache before running a survey")
        super().__init__(cache)

    def _read(self, z, y, x):
        if not (self.cache / f"{z}_{y}_{x}").is_file():
            raise FileNotFoundError(f"Missing m7 block {z}_{y}_{x}")
        return super()._read(z, y, x)


def probes(a, refs, volume, pairs, blocked):
    import between

    lower, upper = (coordinates(refs / f"0139_w{i:03d}") for i in (a, a + 1))
    r = between.bracket(lower, upper)
    path = file(pairs, a, a + 1) if pairs else None
    if path and path.is_file():
        with np.load(path) as data:
            np.testing.assert_array_equal(r.width, data["width"])
            np.testing.assert_array_equal(r.mask, data["mask"])
            return r, data["data"], 0
    before = len(r.width)
    for block in blocked:
        r = omit(r, block)
    return r, profile(volume, r), before - len(r.width)


def survey(refs, cache, out, pairs, blocked, fetch=False):
    volume = Surface(cache) if fetch else CachedVolume(cache)
    if fetch:
        for i in range(23, 60):
            download(refs, i)
    out.mkdir(parents=True, exist_ok=False)
    nets = {i: load(path) for i, path in WEIGHTS.items()}
    totals, files = [], []
    for a in range(23, 59):
        missing_blocks = [item[1:] for item in blocked if item[0] == a]
        r, data, missing = probes(a, refs, volume, pairs, missing_blocks)
        source = fold(a, a + 1)
        x = inputs(r.mask, r.width, np.unpackbits(data, axis=1))
        fit = local_fit(nets[source], x, r.width)
        counts = np.bincount(fit[0].argmax(1), minlength=4)
        entries = export(
            out, f"w{a:03}-w{a + 1:03}", r.mask, r.origin, r.direction, *fit
        )
        info = {"lower": a, "upper": a + 1, "trained_from": source}
        totals.append(
            {
                **info,
                "omitted": missing,
                "rays": len(r.width),
                **{f"k{i}": int(n) for i, n in enumerate(counts)},
                "charts": len(entries),
                "cm2": sum(e["cm2"] for e in entries),
            }
        )
        files.extend({**info, **e} for e in entries)
        print(
            a,
            len(r.width),
            missing,
            len(entries),
            round(totals[-1]["cm2"], 3),
            flush=True,
        )
    write_table(out / "survey.csv", totals)
    write_table(out / "charts.csv", files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("refs", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=Path, help="Reuse complete bracket samples")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing registrations and m7 chunks",
    )
    p.add_argument(
        "--omit",
        type=int,
        nargs=4,
        action="append",
        metavar=("LOWER", "Z", "Y", "X"),
        default=[],
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    survey(args.refs, args.cache, args.out, args.pairs, args.omit, args.fetch)


if __name__ == "__main__":
    main()
