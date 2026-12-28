"""Estimate local sheet likelihood directly from an unsigned byte CT cube."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from torch import nn

from point_cases import ROOT, Crops


def network():
    return nn.Sequential(
        nn.Conv3d(1, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv3d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv3d(12, 12, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv3d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv3d(12, 1, 1),
    )


def prepare(v):
    return (gaussian_filter(v.astype("f"), 0.85)[::2, ::2, ::2] - 105) / 45


def examples(strips, cache, splits, fetch=False):
    crops = Crops(cache, fetch, ROOT / "cube-sources.csv")
    with (ROOT / "cube-location.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] not in splits:
                continue
            grid = np.load(strips / (row["id"] + ".npy"))
            origin = np.rint(grid[24, 56]).astype(int) - 64
            v, mask = crops.read(row, origin)
            yield row, origin, grid - origin, prepare(v), mask[::2, ::2, ::2]


def target(grid, valid):
    """Supervise only the band around the annotated face, omitting its rim."""
    tree = cKDTree(grid.reshape(-1, 3))
    normals = np.cross(*np.gradient(grid, axis=(0, 1)))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True).clip(1.0e-6)
    zyx = np.argwhere(valid)
    pts = zyx[:, ::-1] * 2
    dist, k = tree.query(pts, distance_upper_bound=9)
    ok = np.isfinite(dist)
    i, j = divmod(k[ok], grid.shape[1])
    d = ((pts[ok] - grid[i, j]) * normals[i, j]).sum(-1)
    y = np.full(valid.shape, -1, "f")
    use = (i >= 2) & (j >= 2) & (i < grid.shape[0] - 2) & (j < grid.shape[1] - 2)
    y[tuple(zyx[ok][use].T)] = np.exp(-0.5 * (d[use] / 2.2) ** 2)
    return y


def tensor(batch):
    return torch.from_numpy(np.stack(batch)[:, None]).contiguous(
        memory_format=torch.channels_last_3d
    )


def batches(samples, rng, size=24):
    while True:
        xs, ys = [], []
        for n in rng.integers(len(samples), size=6):
            x, y = samples[n]
            axis = tuple(rng.permutation(3))
            flips = tuple(slice(None, None, int(k)) for k in rng.choice([-1, 1], 3))
            start = rng.integers(6, len(x) - size - 5, 3)
            sel = tuple(map(slice, start, start + size))
            xs.append(
                x[sel].transpose(axis)[flips] * rng.uniform(0.9, 1.1)
                + rng.uniform(-0.15, 0.15)
            )
            ys.append(y[sel].transpose(axis)[flips])
        yield tensor(xs), tensor(ys)


def fit(strips, cache, steps, output, fetch=False):
    rng = np.random.default_rng(1667)
    torch.manual_seed(1667)
    model = network().to(memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0004
    )
    split = {"train": [], "val": []}
    for r, _, g, x, m in examples(strips, cache, split, fetch):
        split[r["split"]].append((x, target(g, m)))
    print({k: len(v) for k, v in split.items()}, flush=True)
    train = batches(split["train"], rng)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    def loss(x, y):
        p = criterion(model(x), y)
        use = y >= 0
        return (p * use).sum() / use.sum().clamp_min(1)

    best = np.inf
    for i in range(1, steps + 1):
        value = loss(*next(train))
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        schedule.step()
        if i % 50 == 0 or i == steps:
            with torch.no_grad():
                val = np.mean(
                    [loss(tensor([x]), tensor([y])).item() for x, y in split["val"]]
                )
            print(i, round(value.item(), 5), round(val, 5), flush=True)
            if val < best:
                best = val
                state = {
                    k: v.detach().numpy().copy() for k, v in model.state_dict().items()
                }
                epoch = i
    with output.open("xb") as f:
        np.savez_compressed(f, **state)
    print("best", epoch, best, flush=True)


def load(path):
    model = network()
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    return model.eval().to(memory_format=torch.channels_last_3d)


@torch.inference_mode()
def predict(model, x):
    estimates = []
    for axis in ((), (1, 2), (0, 1), (0, 2)):
        inp = np.flip(x, axis)
        out = model(tensor([inp])).sigmoid()[0, 0].numpy()
        estimates.append(np.flip(out, axis))
    return np.mean(estimates, axis=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strips", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    fit(args.strips, args.cache, args.steps, args.out, args.fetch)
