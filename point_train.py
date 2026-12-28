"""Estimate the local displacement from an imprecise click to a papyrus surface."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from edge_data import data, examples
from march import unit


def profiles(scan, point, u, v, n):
    q = np.arange(-9, 10, dtype="f4")
    y, x = np.mgrid[-9:10:2, -9:10:2].reshape(2, -1).astype("f4")
    origin = point[:, None] + x[:, None] * u[:, None] + y[:, None] * v[:, None]
    pos = origin[:, :, None] + q[:, None] * n[:, None, None]
    raw = map_coordinates(
        scan,
        pos.transpose(3, 0, 1, 2)[::-1],
        order=1,
        mode="nearest",
        output=np.float32,
    )
    return raw.reshape(len(point), 5, 2, 5, 2, 19).mean((2, 4)).reshape(len(point), -1)


def sample(scan, grid, rng, count):
    dy, dx = np.gradient(grid, axis=(0, 1))
    y, x = rng.integers([4, 4], np.array(grid.shape[:2]) - 4, size=(count, 2)).T
    true = unit(np.cross(dx[y, x], dy[y, x]))
    true *= rng.choice([-1.0, 1.0], size=(count, 1))
    u = unit(dx[y, x])
    v = unit(np.cross(true, u))
    noise = rng.normal(0, 0.13, size=(2, count, 1)).astype("f4")
    n = unit(true + noise[0] * u + noise[1] * v)
    angle = rng.uniform(-np.pi, np.pi, size=(count, 1)).astype("f")
    v = unit(np.cross(n, np.cos(angle) * u + np.sin(angle) * v))
    u = np.cross(v, n)
    offset = rng.uniform(-3.0, 3.0, size=(count, 1)).astype("f4")
    point = grid[y, x] - true * offset
    target = offset * (true * n).sum(1, keepdims=True)
    result = []
    for part in np.array_split(np.arange(count), count // 256):
        result.append(profiles(scan, point[part], u[part], v[part], n[part]))
    return np.concatenate(result), target


def dataset(strips, cache):
    sets = {"train": [], "val": []}
    with ThreadPoolExecutor(4) as pool:
        for row in examples(strips):
            if row["split"] == "test":
                continue
            grid, scan, _ = data(row, strips, cache, pool)
            rng = np.random.default_rng(int(row["rank"][-16:], 16))
            sample_set = sample(
                scan, grid, rng, 4096 if row["split"] == "train" else 1024
            )
            sets[row["split"]].append(sample_set)
            print(row["scroll"], len(sets[row["split"]]), flush=True)
    return {
        k: tuple(np.concatenate(chunk) for chunk in zip(*group, strict=True))
        for k, group in sets.items()
    }


def train(strips, cache, out):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(4)
    torch.manual_seed(211)

    def normal(samples):
        x, y = map(torch.from_numpy, samples)
        return (x - x.mean(1, keepdim=True)) / x.std(
            1, keepdim=True, unbiased=False
        ).clamp_min(4), y

    values = dataset(strips, cache)
    x, y = normal(values.pop("train"))
    a, b = normal(values.pop("val"))
    print(x.shape, a.shape, flush=True)
    model = nn.Sequential(
        nn.Linear(475, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 1)
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.0025)
    best = np.inf
    record = {}
    for epoch in range(20):
        if epoch in (12, 16):
            for group in optim.param_groups:
                group["lr"] *= 0.3
        for ix in torch.randperm(len(x)).split(512):
            optim.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(x[ix]), y[ix], beta=0.5)
            loss.backward()
            optim.step()
        with torch.no_grad():
            error = float((model(a) - b).abs().mean())
            print(epoch + 1, round(error, 5), flush=True)
            if error < best:
                best = error
                record = {
                    f"{k}{i}": v.numpy().copy()
                    for i, layer in enumerate(model[::2])
                    for k, v in (("w", layer.weight.T), ("b", layer.bias))
                }
    with out.open("xb") as f:
        np.savez(f, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("strips", "cache", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    train(a.strips, a.cache, a.out)
