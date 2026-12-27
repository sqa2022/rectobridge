"""Learn signed corrections to a sparse PHerc0139 control lattice."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from layers import download
from native_grid import CHORDS, STEP, UNITS, GridNet, features, gather
from ripple import Surface
from turn_test import reference
from winding import initialize

TRAIN = range(47, 56)


def prepare(folder, refs, volume, i):
    path = folder / f"w{i:03}-{STEP}.npz"
    if path.exists():
        return path
    source = reference(refs, download(refs, i).name)
    controls = source[::STEP, ::STEP].copy()
    controls[controls[..., 2] <= 0] = -1
    base, valid, _ = initialize(controls, STEP)
    lines = gather(volume, base, valid)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pins=controls, lines=lines)
    return path


def example(path, truth):
    with np.load(path) as f:
        base, valid, pins = initialize(f["pins"], STEP)
        x, normals = features(base, valid, pins, f["lines"])
    g = truth[: len(base), : base.shape[1]]
    np.testing.assert_array_equal(base[pins], g[pins])
    y = ((g - base) * normals).sum(-1)
    y[~valid | (g[..., 2] <= 0)] = np.nan
    both = torch.cat((x, torch.from_numpy(y[..., None])), dim=-1)
    return both, np.argwhere(np.isfinite(y))


def crop(examples, rng, size=24):
    crops = []
    for _ in range(10):
        x, coords = examples[rng.integers(len(examples))]
        y, z = coords[rng.integers(len(coords))]
        y = max(0, min(y - size // 2, len(x) - size))
        z = max(0, min(z - size // 2, x.shape[1] - size))
        crops.append(x[y : y + size, z : z + size])
    a = torch.stack(crops)
    f = a[..., :285].reshape(10, size, size, 5, 57)
    b = a[..., 285:]
    if rng.integers(2):
        f = f.transpose(1, 2)[:, :, :, [0, 3, 4, 1, 2]]
        b = b.transpose(1, 2)[..., [0, 1, 3, 2, 4, 5, 6]]
    if rng.integers(2):
        f = f.flip((1, 2))[:, :, :, [0, 2, 1, 4, 3]]
        b = b.flip((1, 2))
    if rng.integers(2):
        f = f.flip(-1)
        b[..., 2:] *= -1
    return (
        torch.cat([f.flatten(-2), b[..., :6]], -1).permute(0, 3, 1, 2),
        b[..., 6],
        b[..., 1],
    )


def criterion(raw, target, pins):
    valid = torch.isfinite(target)
    y = target.nan_to_num()
    score = raw[:, :5]
    sigma = F.softplus(raw[:, 5:]) + 0.085
    ref = [y]
    wt = [valid / (1 + (y / 16) ** 4) * (1 - 0.9 * pins)]
    for ax, h in CHORDS:
        dz = torch.roll(y, -h, ax + 1) - y
        w = torch.sqrt(wt[0] * torch.roll(wt[0], -h, ax + 1))
        w.narrow(ax + 1, w.shape[ax + 1] - h, h).zero_()
        ref.append(dz)
        wt.append(w)
    ref = torch.stack(ref, 1)
    wt = torch.stack(wt, 1)
    err = (score - ref / raw.new_tensor(UNITS)[None, :, None, None]) / sigma
    cost = sigma.log() + 1.5 * torch.log1p(0.5 * err.square())
    return (cost * wt).sum() / wt.sum().clamp_min(1)


def train(examples, path, steps=2750):
    torch.set_num_threads(3)
    torch.manual_seed(67431)
    rng = np.random.default_rng(25872)
    # Keep initialization identical to replacing the 49-bin histogram head.
    net = GridNet(outputs=49)
    net.end[-1] = torch.nn.Conv2d(64, 10, 1)
    net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0035, steps, pct_start=0.12)
    start = time.monotonic()
    for i in range(steps):
        x, y, k = crop(examples, rng)
        val = criterion(net(x), y, k)
        opt.zero_grad(set_to_none=True)
        val.backward()
        opt.step()
        schedule.step()
        if (i + 1) % 250 == 0:
            print(
                i + 1,
                float(val.detach()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    np.savez(path, **{n: t.detach().numpy() for n, t in net.state_dict().items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    args = parser.parse_args()
    volume = Surface(args.cache)
    data = []
    for i in TRAIN:
        path = prepare(args.folder, args.refs, volume, i)
        data.append(example(path, reference(args.refs, f"0139_w{i:03}")))
    train(data, args.out)


if __name__ == "__main__":
    main()
