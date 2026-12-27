"""Train on brackets contained within a single block of 13 windings."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from infill import Weave, inputs
from infill_study import file, pairs


def example(path, k):
    with np.load(path) as data:
        width = data["width"]
        mask = data["mask"]
        x = inputs(mask, width, np.unpackbits(data["data"], axis=1))
        y = np.full((*mask.shape, 3), np.nan, "f4")
        if k:
            y[mask, :k] = data["truth"] / width[:, None]
    # Compress the resident training set. Keep distances at their original precision.
    profile = np.rint(x[..., :81] * 255).astype("u1")
    return (
        torch.from_numpy(profile),
        torch.from_numpy(x[..., 81:].copy()),
        torch.from_numpy(y),
        np.argwhere(mask),
        k,
    )


def crop(samples, rng, batch=8, h=20):
    patches = []
    info = []
    labels = []
    counts = []
    for _ in range(batch):
        profile, meta, target, coords, k = samples[rng.integers(len(samples))]
        i, j = coords[rng.integers(len(coords))]
        i = max(0, min(i - h // 2, len(meta) - h))
        j = max(0, min(j - h // 2, meta.shape[1] - h))
        box = np.s_[i : i + h, j : j + h]
        patches.append(profile[box])
        info.append(meta[box])
        labels.append(target[box])
        counts.append(k)
    z = torch.stack(patches).float() / 255
    m = torch.stack(info)
    y = torch.stack(labels)
    if rng.integers(2):
        z = z.flip(-1)
        for i, k in enumerate(counts):
            if k:
                y[i, :, :, :k] = 1 - y[i, :, :, :k].flip(-1)
    z[rng.random(batch) < 0.10] = 0
    x = torch.cat([z, m], dim=-1)
    if rng.integers(2):
        x = x.transpose(1, 2)
        y = y.transpose(1, 2)
    for axis in (1, 2):
        if rng.integers(2):
            x = x.flip(axis)
            y = y.flip(axis)
    return x.permute(0, 3, 1, 2), y, torch.tensor(counts)


def objective(x, y, k, pred, count):
    valid = x[:, 82]
    score = F.cross_entropy(
        count, k[:, None, None].expand(-1, *x.shape[2:]), reduction="none"
    )
    score = (score * valid).sum() / valid.sum()
    d = torch.arange(65, dtype=y.dtype) / 64
    gap = x[:, 81, :, :, None, None] * 50
    err = (y.nan_to_num()[..., None] - d) * gap
    prob = pred.permute(0, 3, 4, 1, 2).log_softmax(-1)
    soft = F.softmax(-0.5 * err**2, dim=-1)
    loss = -(soft * prob).sum(-1)
    # Scale the integrated CDF error by the physical bin width.
    diff = (prob.exp() - soft).cumsum(-1)
    loss = loss + 0.34 * (gap[..., 0] / 64) * diff.square().sum(-1)
    labeled = torch.isfinite(y)
    return (loss * labeled).sum() / labeled.sum().clamp_min(1) + 0.22 * score


def train(work, start, path, steps=4250):
    torch.set_num_threads(2)
    torch.manual_seed(2793)
    rng = np.random.default_rng(4328)
    data = [
        example(file(work, a, b), b - a - 1)
        for a, b in pairs(start)
        if b - a > 1 or a % 2
    ]
    net = Weave().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.004, steps, pct_start=0.1)
    for i in range(steps):
        x, y, k = crop(data, rng)
        pred, n = net(x, k)
        cost = objective(x, y, k, pred, n)
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        sched.step()
        if (i + 1) % 250 == 0:
            print(i + 1, float(cost.detach()), flush=True)
    np.savez(path, **{n: t.detach().numpy() for n, t in net.state_dict().items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("start", type=int, choices=(23, 47))
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    train(args.work, args.start, args.weights)
