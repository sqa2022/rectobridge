"""Fit the edge tracker on CPU. PyTorch is only needed to retrain it."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from atlas import split
from march import normalise


def read(files, subset):
    x, y = [], []
    for path in files:
        if split(path.name.partition("-")[0]) != subset:
            continue
        with np.load(path) as d:
            x.append(normalise(d["image"].astype(np.float32)))
            y.append(d["y"].astype(np.float32))
    return torch.from_numpy(np.vstack(x)), torch.from_numpy(np.vstack(y))


def fit(folder, out, epochs=20):
    torch.manual_seed(711)
    torch.set_num_threads(4)
    files = sorted(folder.glob("*.npz"))
    x, y = read(files, "train")
    vx, vy = read(files, "val")
    print(f"train {len(x)}  validation {len(vx)}", flush=True)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    start = time.monotonic()
    best = float("inf")
    for epoch in range(epochs):
        for rows in torch.randperm(len(x)).split(1024):
            loss = nn.functional.smooth_l1_loss(net(x[rows]), y[rows], beta=0.65)
            opt.zero_grad()
            loss.backward()
            opt.step()
        lr.step()
        with torch.no_grad():
            pred = torch.cat([net(a) for a in vx.split(2048)])
            mae = (pred - vy).abs().mean(0)
            score = mae[-1].item()
            print(
                epoch + 1, mae.tolist(), round(time.monotonic() - start, 2), flush=True
            )
            if score < best:
                best = score
                params = {}
                for i, layer in enumerate(net[::2]):
                    params[f"w{i}"] = layer.weight.numpy().T.copy()
                    params[f"b{i}"] = layer.bias.numpy().copy()
                np.savez(out, **params)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    fit(args.folder, args.out)
