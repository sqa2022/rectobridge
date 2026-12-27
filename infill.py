"""Count and place up to three intervening sheets between two registered surfaces."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from next_layer import conv

ROOT = Path(__file__).resolve().parent
WEIGHTS = {23: ROOT / "infill23.npz", 47: ROOT / "infill47.npz"}


def inputs(mask, width, profile):
    """Express every ray in fractions of its own length, keeping the length in channel 81."""
    if (
        width.ndim != 1
        or len(width) != mask.sum()
        or profile.ndim != 2
        or len(profile) != len(width)
    ):
        raise ValueError("Each supported vertex needs one length and one line")
    if (
        not len(width)
        or not np.isfinite(width).all()
        or width.min() <= 8
        or width.max() + 4 >= profile.shape[1]
    ):
        raise ValueError("Expected rays longer than eight voxels sampled from depth -4")
    result = np.zeros((*mask.shape, 83), "f4")
    fractions = np.linspace(-0.125, 1.125, 81, dtype="f4")
    points = width[:, None].astype("f4") * fractions + 4
    left = np.floor(points).astype("i4")
    d = points - left
    r = np.arange(len(width))[:, None]
    z = (
        profile[r, left.clip(0, profile.shape[1] - 1)] * (1 - d)
        + profile[r, (left + 1).clip(0, profile.shape[1] - 1)] * d
    )
    z[(points < 0) | (points > width[:, None] + 8)] = 0
    result[mask, :81] = z
    result[mask, 81] = width / 50
    result[mask, 82] = 1
    return result


class Weave(nn.Module):
    """Shared spatial features for counting sheets and localizing each one."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(83, 128, 1), conv(128, 80, 1))
        self.wave = nn.Sequential(conv(80, 64), conv(64, 64), conv(64, 64))
        self.scope = nn.Sequential(
            nn.AvgPool2d(2), conv(64, 64), conv(64, 64), conv(64, 64), conv(64, 64)
        )
        self.count = nn.Sequential(conv(208, 48, 1), nn.Conv2d(48, 4, 1))
        self.row = nn.Sequential(
            conv(212, 156, 1), conv(156, 128, 1), nn.Conv2d(128, 195, 1)
        )

    def embed(self, x):
        z = (x[:, :81] - 0.27 * x[:, 82:]) * 3
        t = torch.cat([z, 4 * (x[:, 81:82] - x[:, 82:]), x[:, 82:]], 1)
        a = self.stem(t)
        b = self.wave(a)
        c = F.interpolate(
            self.scope(b), x.shape[-2:], mode="bilinear", align_corners=False
        )
        t = torch.cat([a, b, c], 1)
        return t, self.count(t)

    def slots(self, t, k):
        code = F.one_hot(k, 4).float()[:, :, None, None]
        z = self.row(torch.cat([t, 3 * code.expand(-1, -1, *t.shape[-2:])], 1))
        return z.unflatten(1, (3, 65))

    def forward(self, x, k):
        t, n = self.embed(x)
        return self.slots(t, k), n


def load(path):
    net = Weave()
    with np.load(path) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w})
    return net.eval().to(memory_format=torch.channels_last)


def position(p, width):
    """Start at the median, then reweight the bins by their distance in scan voxels."""
    cum = p.cumsum(-1)
    index = (cum < 0.5).sum(-1)[..., None]
    high = np.take_along_axis(cum, index, -1)
    mass = np.take_along_axis(p, index, -1)
    center = (index + 0.5 - (high - 0.5) / mass.clip(0.00001)).astype("f4")
    pitch = width[:, None, None].astype("f4") / 64
    bins = np.arange(65, dtype="f4")
    for _ in range(4):
        r = p / (1 + ((bins - center) * pitch / 2.5) ** 2)
        center = (r @ bins / r.sum(-1))[..., None]
    z = (center * pitch)[..., 0]
    # Reserve a small gap between consecutive slots, including the two anchors.
    steps = np.arange(1, z.shape[1] + 1)
    gap = np.minimum(3, width[:, None] / (z.shape[1] + 1))
    room = np.maximum(0, width[:, None] - gap * (z.shape[1] + 1))
    z = np.sort(z - steps * gap, axis=1).clip(0, room) + steps * gap
    # Mass within three voxels is a ranking signal for review.
    confidence = (p * (np.abs(bins * pitch - z[..., None]) <= 3)).sum(-1)
    return z, confidence


def encode(net, x, width, count_only):
    forward = torch.from_numpy(x).permute(2, 0, 1)[None]
    mask = forward[0, 82] > 0
    if not mask.any() or mask.sum().item() != len(width):
        raise ValueError("Need one width per supported vertex")
    backward = torch.cat([forward[:, :81].flip(1), forward[:, 81:]], 1)
    embeddings = []
    scores = []
    for view in (forward, backward):
        code, logits = net.embed(view)
        scores.append(logits[0, :, mask])
        if not count_only:
            embeddings.append(code)
    return mask, embeddings, scores


@torch.inference_mode()
def predict(net, x, width, k=None, *, count_only=False):
    """Average count logits across valid rays and both depth orientations."""
    if k is not None and k not in (0, 1, 2, 3):
        raise ValueError("Choose zero through three sheets")
    mask, embeddings, scores = encode(net, x, width, count_only)
    votes = torch.stack([s.mean(1) for s in scores]).mean(0).softmax(0).numpy()
    if k is None:
        k = int(votes.argmax())
    if k == 0 or count_only:
        empty = np.empty((len(width), 0), "f4")
        return votes, empty, empty
    p = None
    for i, code in enumerate(embeddings):
        dist = net.slots(code, torch.tensor([k]))[0, :k].softmax(1)
        if i:
            dist = dist.flip((0, 1))
        part = dist[:, :, mask].permute(2, 0, 1)
        p = part if p is None else p + part
    return votes, *position((p * 0.5).numpy(), width)


@torch.inference_mode()
def local_fit(net, x, width):
    """Choose a count on each ray. Unoccupied slots have NaN depth and zero mass."""
    if net.training:
        raise ValueError("Use an evaluation model for per-ray fitting")
    mask, codes, scores = encode(net, x, width, False)
    votes = torch.stack(scores).mean(0).T.softmax(1)
    count = votes.argmax(1)
    z = np.full((len(width), 3), np.nan)
    quality = np.zeros_like(z)
    # Spatial context is already in the embedding. Only the pointwise head
    # depends on k, so it can run on a compact row of rays with the same count.
    features = [code[:, :, mask] for code in codes]
    for k in (1, 2, 3):
        take = count == k
        if not take.any():
            continue
        distributions = []
        for t in features:
            dist = net.slots(t[:, :, None, take], torch.tensor([k]))
            distributions.append(dist[0, :k, :, 0].softmax(1))
        mean = (distributions[0] + distributions[1].flip((0, 1))) * 0.5
        select = take.numpy()
        z[select, :k], quality[select, :k] = position(
            mean.permute(2, 0, 1).numpy(), width[select]
        )
    return votes.numpy(), z, quality
