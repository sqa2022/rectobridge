"""Train on PHerc0139 W047 → W048 through W055 → W056."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from layers import DATA, DEV, TRAIN, load
from next_layer import DEPTHS, Step, predict


def packed(path, i):
    profile, mask, depth = load(path, i)
    grid = np.zeros((*mask.shape, 67), "f4")
    grid[mask, :65] = (profile - 0.2) * 3
    grid[mask, 65] = 1
    grid[mask, 66] = depth
    return torch.from_numpy(grid).permute(2, 0, 1)


def sample(grids, rng, size=48):
    grid = grids[int(rng.integers(len(grids)))]
    h, w = grid.shape[1:]
    for _ in range(200):
        i, j = rng.integers([h - size + 1, w - size + 1])
        crop = grid[:, i : i + size, j : j + size]
        if crop[65].mean() > 0.55:
            break
    else:
        raise ValueError("No supported training patch")
    if rng.integers(2):
        crop = crop.flip(1)
    return crop.rot90(int(rng.integers(4)), (1, 2))


def targets(depth):
    bins = torch.from_numpy(DEPTHS)[None, :, None, None]
    bell = torch.exp(-0.5 * ((depth - bins) / 0.95).square())
    soft = bell / bell.sum(1, keepdim=True).clamp_min(1e-10)
    # The other mesh can end before this one. Downweight missing intersections.
    return torch.cat((soft, 0.35 * torch.isinf(depth)), 1)


def train(path, out, steps):
    torch.manual_seed(173)
    torch.set_num_threads(4)
    rng = np.random.default_rng(173)
    model = Step()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, total_steps=steps, pct_start=0.1
    )
    grids = [packed(path, i) for i in TRAIN]
    profile, mask, truth = load(path, DEV)
    for k in range(1, steps + 1):
        batch = torch.stack([sample(grids, rng) for _ in range(4)])
        model.train()
        opt.zero_grad()
        logits = model(batch[:, :66])
        y = targets(batch[:, 66:]) * batch[:, 65:66]
        loss = F.cross_entropy(logits, y, reduction="sum") / y.sum()
        loss.backward()
        opt.step()
        schedule.step()
        if k % 200 == 0 or k == steps:
            pred, prob = predict(model.eval(), profile, mask)
            err = np.abs(pred - truth)
            print(
                k,
                round(loss.item(), 4),
                "w056 within 2, over 6, top half within 2",
                np.round(
                    [
                        (err <= 2).mean(),
                        (err > 6).mean(),
                        (err[prob >= np.median(prob)] <= 2).mean(),
                    ],
                    4,
                ),
                flush=True,
            )
    np.savez_compressed(out, **{k: v.numpy() for k, v in model.state_dict().items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    train(args.data, args.out, args.steps)
