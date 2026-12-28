"""Fit a small convolutional correction to local papyrus heights and slopes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn


def model():
    return nn.Sequential(
        nn.Conv2d(32, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )


def weights(path):
    net = model()
    with np.load(path, allow_pickle=False) as params:
        net.load_state_dict({k: torch.from_numpy(a) for k, a in params.items()})
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite model")
    return net.eval().to(memory_format=torch.channels_last)


def split(z, fold):
    """Hold out one entire band. Disallow overlapping mask cubes near its ends."""
    z = np.asarray(z)
    if (
        fold not in range(3)
        or not np.isfinite(z).all()
        or np.any((z < 5376) | (z >= 9984))
    ):
        raise ValueError("Expected a height in the three PHerc0175A bands")
    lo = 5376 + 1536 * fold
    hi = lo + 1536
    return (z < lo - 416) | (z >= hi + 416), (z >= lo) & (z < hi)


def subset(pack, ids):
    image = torch.from_numpy(np.ascontiguousarray(pack["inp"][ids])).permute(0, 3, 1, 2)
    height = torch.from_numpy(pack["base"][ids]) - 128
    targets = torch.from_numpy(pack["target"][ids])
    grid = targets[:, :, 1:3] / 160
    return image, height, targets, grid


def augment(batch, ids, rng):
    """Flip the slice stack, transpose chart axes and reflect either tangent."""
    x, h, t, grid = [v[ids] for v in batch]
    if rng.integers(2):
        # First 25 channels sample the mask along the normal. These three
        # remaining inputs encode signed depths or differences.
        x[:, :25] = x[:, :25].flip(1)
        x[:, [28, 29, 31]] *= -1
        h = -h
        t[:, :, [0, 3]] *= -1
    if rng.integers(2):
        x = x.transpose(2, 3)
        h = h.transpose(1, 2)
        grid = grid.flip(2)
        t = t[:, :, [0, 2, 1, 3, 5, 4]]
    for i in (0, 1):
        if rng.integers(2):
            x = x.flip(3 - i)
            h = h.flip(2 - i)
            grid[:, :, i] *= -1
            t[:, :, [i + 1, i + 4]] *= -1
    return x.contiguous(memory_format=torch.channels_last), h, t, grid


def slopes(d, grid):
    """Derivatives of the two triangles on opposite sides of the NW-SE diagonal."""
    a = torch.floor(grid * 20 + 20).long().clamp(0, 39)
    ix = a[:, :, 1] * 41 + a[:, :, 0]
    w = d.flatten(1)
    nw, ne, sw, se = [w.gather(1, ix + i) for i in (0, 1, 41, 42)]
    right = (grid[:, :, 0] * 20 + 20 - a[:, :, 0]) > (
        grid[:, :, 1] * 20 + 20 - a[:, :, 1]
    )
    sx = torch.where(right, ne - nw, se - sw) / 8
    sy = torch.where(right, se - ne, sw - nw) / 8
    return sx, sy


def loss(net, batch):
    image, base, target, grid = batch

    def pick(q):
        return fn.grid_sample(q[:, None], grid.unsqueeze(1), align_corners=True)[
            :, 0, 0
        ]

    d = base + 4 * net(image)[:, 0]
    sx, sy = slopes(d, grid)
    normal = target[:, :, 3:]
    cosine = abs(
        normal[:, :, 0] - normal[:, :, 1] * sx - normal[:, :, 2] * sy
    ) / torch.sqrt(sx * sx + sy * sy + 1)
    residual = pick(d) - target[:, :, 0]
    valid = (pick(image[:, 25]) > 0.99) & (abs(normal[:, :, 0]) > 0.35)
    dist = abs(residual) * abs(normal[:, :, 0])
    term = torch.log1p((dist / 1.75) ** 2) + 2.5 * torch.log1p(
        22 * (1 - cosine.clamp(0, 1))
    )
    return (term * valid).sum() / valid.sum().clamp(min=1)


def train(pack, out, fold, steps=1600):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(1667)
    rng = np.random.default_rng(1667)
    net = model().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    use, holdout = split(pack["m"][:, 2], fold)
    data = subset(pack, use)
    print("band", fold, "fit", use.sum(), "test", holdout.sum(), flush=True)
    for i in range(1, steps + 1):
        batch = augment(data, rng.integers(use.sum(), size=16), rng)
        value = loss(net, batch)
        opt.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        if i in [int(0.65 * steps), int(0.90 * steps)]:
            opt.param_groups[0]["lr"] *= 0.3
        if i % 400 == 0:
            print(i, value.item(), flush=True)
    with out.open("xb") as f:
        np.savez(f, **{k: v.numpy() for k, v in net.state_dict().items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    a = parser.parse_args()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    with np.load(a.archive, allow_pickle=False) as f:
        pack = dict(f)
    if pack["m"].shape != (815, 3):
        raise ValueError("Use the PHerc0175A archive")
    for k in range(3) if a.fold is None else (a.fold,):
        train(pack, a.out / f"band-{k}.npz", k)
