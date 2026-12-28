"""Compare local grids on held-out height bands and a second scroll."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from band_score import panel as single_band
from incline import boxes, grid, inputs, predict
from incline_train import split, weights
from march_local import March
from mates import table
from ray_check import Rays
from tower_score import CUTS, panel


def references(strips, scroll):
    if scroll == "PHerc0175A":
        return panel(strips)
    if scroll == "PHerc0800":
        return single_band(strips, "PHerc0800_z5376-6912")
    raise ValueError("No reference panel")


def training_item(kernel, mask, point, origin, reference):
    images, base, rotation = inputs(kernel, mask, point - origin)
    _, xyz, n = reference
    coords = (xyz - point) @ rotation
    normals = n @ rotation
    return images, base, rotation, np.column_stack([coords, normals]).astype("f")


def prepare(strips, scroll, cache, library, output):
    if output.exists():
        raise FileExistsError(output)
    refs = references(strips, scroll)
    marks = np.stack([np.load(strips / (key + ".npy"))[24, 56] for key, _, _ in refs])
    offsets, blocks = boxes(scroll, marks, cache)
    kernel = March(library)

    def row(j):
        v = np.unpackbits(blocks[j], axis=-1)
        return training_item(kernel, v, marks[j], offsets[j], refs[j])

    with ThreadPoolExecutor(3) as pool:
        x, b, r, t = map(np.stack, zip(*pool.map(row, range(len(marks))), strict=True))
    with output.open("xb") as stream:
        np.savez(stream, inp=x, base=b, m=marks, R=r, target=t)


def corrected(pack, folder, scroll):
    n = len(pack["m"])
    groups = np.full(n, 2, dtype=int)
    result = np.empty_like(pack["base"])
    folds = (0, 1, 2) if scroll == "PHerc0175A" else (2,)
    for k in folds:
        use = (
            split(pack["m"][:, 2], k)[1] if scroll == "PHerc0175A" else np.ones(n, bool)
        )
        groups[use] = k
        result[use] = predict(
            weights(folder / f"band-{k}.npz"), pack["inp"][use], pack["base"][use]
        )
    return groups, result


def metric(ref, mesh):
    ray = Rays([ref], cosine=np.cos(np.deg2rad(15)))
    if mesh is not None:
        ray.measure(mesh)
    return ray.best


def compare(pack, refs, folder, scroll):
    if len(pack["m"]) != len(refs):
        raise ValueError("Reference count mismatch")
    folds, estimate = corrected(pack, folder, scroll)
    for j, ref in enumerate(refs):
        mark = pack["m"][j]
        rot = pack["R"][j]
        if not np.allclose((ref[1] - mark) @ rot, pack["target"][j, :, :3], atol=1e-4):
            raise ValueError("Reference order mismatch")
        depths = (("local", pack["base"][j]), ("corrected", estimate[j]))
        row = {"strip": j, "fold": int(folds[j]), "n": len(ref[1])}
        z = ref[1][:, 2]
        cut = next(
            (c for c in CUTS if (z <= c - 8).sum() >= 12 and (z >= c + 8).sum() >= 12),
            0,
        )
        row["cut"] = cut
        for name, depth in depths:
            mesh = grid(mark, rot, depth, pack["inp"][j, :, :, 25] > 0)
            hits = metric(ref, mesh)
            row[name + "_found"] = int(mesh is not None)
            for limit in [2, 3, 6]:
                ok = hits <= limit
                row[name + str(limit)] = int(ok.sum())
                if limit == 3:
                    row[name + "_both"] = int(
                        cut > 0
                        and min(ok[z <= cut - 8].mean(), ok[z >= cut + 8].mean()) >= 0.5
                    )
        yield row


def score(strips, scroll, archive, models, output):
    refs = references(strips, scroll)
    with np.load(archive, allow_pickle=False) as f:
        pack = dict(f)
    rows = list(compare(pack, refs, models, scroll))
    table(output, rows)
    print(
        scroll,
        len(rows),
        {
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k not in ("strip", "fold", "cut")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["prepare", "score"])
    parser.add_argument("strips", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--scroll", choices=["PHerc0175A", "PHerc0800"], required=True)
    for name in ("cache", "library", "models", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(5)
    if args.job == "prepare":
        if not args.cache or not args.library:
            parser.error("Supply --cache and --library")
        prepare(args.strips, args.scroll, args.cache, args.library, args.archive)
    else:
        if not args.models or not args.output:
            parser.error("Supply --models and --output")
        score(args.strips, args.scroll, args.archive, args.models, args.output)
