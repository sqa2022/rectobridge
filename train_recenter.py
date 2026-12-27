"""Create masked tracing problems from W047–055 and train the local normal correction."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.spatial import cKDTree
from torch.nn import functional as F

from front import angles
from layers import download
from next_layer import conv
from recenter import Offset, context, features, profiles
from ripple import Surface, follow
from turn_test import reference

TRAIN = range(47, 56)


def windows(grid, seed, count=10):
    """Resample a 40-cell square with a three-cell halo at quarter pitch."""
    rng = np.random.default_rng(seed)
    complete = (
        uniform_filter((grid[..., 2] > 0).astype("f8"), 47, mode="constant") > 1 - 1e-8
    )
    centres = np.argwhere(complete)
    coords = np.indices((160, 160), dtype="f4") / 4 + 3
    for y, x in centres[rng.choice(len(centres), count, replace=False)]:
        patch = grid[y - 23 : y + 24, x - 23 : x + 24]
        yield np.stack(
            [map_coordinates(t, coords, order=3) for t in patch.transpose(2, 0, 1)], -1
        )


def problem(i):
    """Three open extensions, one gap between two sides and one enclosed hole."""
    area = np.zeros((160, 160), bool)
    area[24:-24, 24:-24] = True
    known = ~area
    if i % 5 < 3:
        known[:] = False
        known[24:-24, :24] = True
    elif i % 5 == 3:
        known[:24] = known[-24:] = False
    return known, area


def target(draft, truth, normals, area):
    """Distance to the local reference plane along a draft normal."""
    valid = np.ones(truth.shape[:2], bool)
    reference_normals = angles(truth, valid).reshape(truth.shape)
    nearest = cKDTree(truth.reshape(-1, 3)).query(draft[area])[1]
    r, c = np.unravel_index(nearest, valid.shape)
    delta = truth[r, c] - draft[area]
    ref = reference_normals[r, c]
    overlap = (ref * normals[area]).sum(-1)
    height = (delta * ref).sum(-1) / np.maximum(overlap, 0.5)
    lateral = np.linalg.norm(delta - height[:, None] * normals[area], axis=-1)
    height[(overlap < 0.75) | (lateral > 5)] = np.nan
    return height


def generate(i, out, refs, volume):
    grid = reference(refs, download(refs, i).name)
    for j, truth in enumerate(windows(grid, 4400 + i)):
        path = out / f"{i}-{j:02}.npz"
        if path.exists():
            continue
        k, s = problem(j)
        g = follow(volume, np.where(k[..., None], truth, -1), k, s, 20.5 / 4)
        n = angles(g, k | s).reshape(g.shape)
        a = profiles(volume, g, k | s, context(k, s))
        np.savez_compressed(path, g=g, k=k, s=s, a=a, t=target(g, truth, n, s))


def samples(folder):
    rows = []
    for i in TRAIN:
        for j in range(10):
            with np.load(folder / f"{i}-{j:02}.npz") as v:
                g, k, s, a, t = [v[q] for q in ("g", "k", "s", "a", "t")]
            x, _ = features(g, k, s, a)
            y = np.full(s.shape, np.nan, "f4")
            y[s] = t
            rows.append(np.concatenate([x, y[..., None]], axis=2)[10:-10, 10:-10])
    return torch.from_numpy(np.stack(rows))


def train(folder, weights):
    torch.set_num_threads(3)
    torch.manual_seed(4597)
    rng = np.random.default_rng(1990)
    # Reproduce the initial weights of the original ray-only experiment.
    # Expand its input to take the known mask and three curvature channels.
    net = Offset(channels=32)
    net.local[0] = conv(36, 32, 1)
    net.to(memory_format=torch.channels_last)
    data = samples(folder)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    steps = 1150
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, steps, pct_start=0.1)
    for _ in range(steps):
        boxes = rng.integers([0, 0, 0], [len(data), 101, 101], (8, 3))
        batch = torch.stack([data[j, y : y + 40, x : x + 40] for j, y, x in boxes])
        if rng.integers(2):
            batch = batch.transpose(1, 2)
        if rng.integers(2):
            batch = batch.flip(1)
        if rng.integers(2):
            batch = batch.flip(2)
        raw = batch[..., 36]
        y = torch.nan_to_num(raw)
        w = torch.isfinite(raw) * (1 / (1 + (y / 5) ** 4))
        pred = net(batch[..., :36].permute(0, 3, 1, 2))
        error = F.smooth_l1_loss(pred, y, beta=1.8, reduction="none")
        loss = (error * w).sum() / w.sum().clamp(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    np.savez(weights, **{k: x.cpu().numpy() for k, x in net.state_dict().items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    args = p.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    for i in TRAIN:
        if not all((args.data / f"{i}-{j:02}.npz").exists() for j in range(10)):
            generate(i, args.data, args.refs, Surface(args.cache))
    train(args.data, args.weights)


if __name__ == "__main__":
    main()
