"""Train the signed height and slope estimator on the W047–055 phase drafts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_recenter import samples
from transport import EDGES, SCALES, Tilt


def jitter(batch, height):
    """Resample a 23-bin interval inside each 31-bin ray, with linear interpolation."""
    at = height[..., None] + torch.arange(4, 27)
    lo = at.floor().long()
    lower = torch.gather(batch, -1, lo)
    upper = torch.gather(batch, -1, (lo + 1).clamp_max(30))
    line = torch.lerp(lower, upper, at - lo)
    return torch.cat((line, batch[..., 31:36]), dim=-1)


def likelihood(y, w, logits):
    targets = [y]
    weights = [w]
    for axis, h in EDGES:
        dim = axis + 1
        targets.append(torch.roll(y, -h, dim) - y)
        pair = w * torch.roll(w, -h, dim)
        pair.narrow(dim, w.shape[dim] - h, h).zero_()
        weights.append(pair)
    truth = torch.stack(targets, 1)
    weights = torch.stack(weights, 1)
    units = truth.new_tensor(SCALES)[None, :, None, None]
    # A Student t likelihood (two degrees of freedom) limits the cost of
    # the long tails when a draft lands a whole layer away.
    scale = F.softplus(logits[:, 5:]) + 0.07
    residual = (logits[:, :5] - truth / units) / scale
    cost = torch.log(scale) + 1.5 * torch.log1p(0.5 * residual**2)
    mass = weights.sum((0, 2, 3)).clamp_min(1)
    return ((cost * weights).sum((0, 2, 3)) / mass).mean()


def crop(data, rng):
    slices = rng.integers([0, 0, 0], [len(data), 101, 101], (8, 3))
    batch = torch.stack([data[j, y : y + 40, x : x + 40] for j, y, x in slices])
    if rng.integers(2):
        batch = batch.transpose(1, 2)
    if rng.integers(2):
        batch = batch.flip(1)
    if rng.integers(2):
        batch = batch.flip(2)
    if rng.integers(2):
        batch[..., :31] = batch[..., :31].flip(-1)
        batch[..., 33:] *= -1

    noise = torch.zeros(8, 40, 40)
    if rng.integers(3):
        noise = F.interpolate(
            torch.randn(8, 1, 2, 2) * 2.7, (40, 40), mode="bilinear", align_corners=True
        )[:, 0].clamp(-4, 4)
        noise *= 1 - batch[..., 32]
    raw = batch[..., 36]
    height = torch.nan_to_num(raw)
    weight = torch.isfinite(raw) / (1 + (height / 11) ** 4)
    x = jitter(batch, noise).permute(0, 3, 1, 2)
    return x, height - noise, weight


def train(folder, weights):
    torch.set_num_threads(3)
    torch.manual_seed(3137)
    rng = np.random.default_rng(819)
    data = samples(folder)
    model = Tilt().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
    steps = 1600
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.1)
    for i in range(steps):
        x, y, w = crop(data, rng)
        loss = likelihood(y, w, model(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (i + 1) % 200 == 0:
            print(i + 1, round(loss.item(), 5), flush=True)
    np.savez(weights, **{k: v.detach().numpy() for k, v in model.state_dict().items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Training directory produced by train_recenter.py"
    )
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    train(args.data, args.weights)
