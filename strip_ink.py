"""Test continuity of Stos ink scores across exported seam vertices."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from join_scan import block, fetch, url
from repair import read_mesh


def windows(grid, plan, limit=2):
    """Pick up to two distinct 128-cubes per seam before looking at the CT."""
    for left, right in itertools.pairwise(plan):
        x = right["column"]
        band = grid[:, x - 2 : x + 2, ::-1]
        rows = np.arange(2, len(grid) - 2)
        points = band[rows[:, None] + np.arange(-2, 3)]
        keys = np.floor(points[:, 2, 1] / 128).astype(int)
        local = points - keys[:, None, None] * 128
        margin = np.minimum(local, 124 - local).min(axis=(1, 2, 3))
        seen = set()
        for k in np.argsort(-margin, kind="stable"):
            if margin[k] < 6 or len(seen) >= limit:
                break
            key = tuple(map(int, keys[k]))
            if key in seen or (points[k] < 0).any():
                continue
            seen.add(key)
            yield left["map"], right["map"], int(rows[k]), key, local[k]


def load_predictor(checkpoint):
    import stos_model as api
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = api.stos(api.config_from_settings(state["settings"]))
    model.load_state_dict(state["teacher"])
    if (
        model.field_stride != 4
        or model.config.view_side != 128
        or model.ink_head != "linear"
    ):
        raise ValueError("Use the linear fs4 teacher")
    model.eval()

    @torch.inference_mode()
    def predict(cube, query):
        valid = cube.reshape(128, 16, 8, 16, 8).any((2, 4)).repeat(8, 1).repeat(8, 2)
        if not valid[tuple(np.rint(query).astype(int).T)].all():
            return None
        image = torch.tensor(cube, dtype=torch.float32)[None] / 255
        field = model(image, torch.as_tensor(valid)[None])[0]
        features = api.sample_field(field, torch.tensor(query, dtype=torch.float32), 4)
        return api.ink_logits(model.ink, features).numpy()

    return predict


def differences(logits):
    """Compare aligned and shifted pairs with identical endpoint marginals."""
    p = 1 / (1 + np.exp(-np.asarray(logits, float)))
    for edge in (0, 1, 2):
        a, b = p[:, edge], p[:, edge + 1]
        same = (abs(a[:3] - b[:3]) + abs(a[2:] - b[2:])) / 2
        # Symmetric controls keep the same margins on the left and right.
        shifted = (abs(a[:3] - b[2:]) + abs(a[2:] - b[:3])) / 2
        yield float(same.mean()), float(shifted.mean())


def paths(folder, scan):
    root = json.loads((folder / "layout.json").read_bytes())
    for item in root["segments"]:
        sub = (folder / item["folder"]).resolve()
        if sub.parent != folder.resolve():
            raise ValueError("Bad segment path")
        grid, meta = read_mesh(sub, native=False)
        if meta.get(
            "scale_factor"
        ) != 0.25 or f"/{meta.get('volume_uuid')}-" not in url(scan):
            raise ValueError("The CT must match the level 2 winding grid")
        yield from windows(grid, item["tiles"])


def run(items, scan, cache, predict, out):
    if (cache / scan / "origin.txt").read_text().strip() != url(scan):
        raise ValueError("Wrong CT cache")
    with out.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["left", "right", "row", "edge", "aligned", "displaced"])
        for a, b, row, key, points in items:
            tile = block(cache / scan / "_".join(map(str, key)))
            logits = predict(tile, points.reshape(-1, 3))
            if logits is None:
                w.writerow([a, b, row, "missing", "", ""])
                continue
            for edge, (aligned, shift) in zip(
                ("left", "seam", "right"), differences(logits.reshape(5, 4))
            ):
                w.writerow([a, b, row, edge, round(aligned, 7), round(shift, 7)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", choices=["PHerc0332", "PHerc1451"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    items = list(paths(args.folder, args.scan))
    if args.fetch:
        fetch(args.cache, args.scan, {p[3] for p in items}, 3, 0.4)
    run(items, args.scan, args.cache, load_predictor(args.weights), args.out)
