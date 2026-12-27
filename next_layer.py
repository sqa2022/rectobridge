"""Local distribution of normal distances to the adjacent papyrus sheet."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).with_name("step.npz")
DEPTHS = np.arange(1, 46, dtype="f4")


def conv(a, b, kernel=3):
    return nn.Sequential(
        nn.Conv2d(a, b, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(66, 64, 1), conv(64, 48, 1))
        self.fine = nn.Sequential(conv(48, 32), conv(32, 32))
        self.coarse = nn.Sequential(
            nn.AvgPool2d(2), conv(32, 48), conv(48, 48), conv(48, 32)
        )
        self.out = nn.Sequential(
            conv(112, 64, 1), conv(64, 64, 1), nn.Conv2d(64, 46, 1)
        )

    def forward(self, x):
        local = self.local(x)
        fine = self.fine(local)
        coarse = F.interpolate(
            self.coarse(fine), size=x.shape[2:], mode="bilinear", align_corners=False
        )
        return self.out(torch.cat((local, fine, coarse), dim=1))


def inputs(profile, mask):
    x = np.zeros((*mask.shape, 66), "f4")
    x[mask, :65] = (profile - 0.2) * 3
    x[mask, 65] = 1
    return torch.from_numpy(x).permute(2, 0, 1)


def read_model(weights=WEIGHTS):
    model = Step()
    with np.load(weights) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w})
    return model.eval()


def decode(prob):
    """Locate the most probable five-bin interval; refine its centre locally."""
    bins = prob[:, :-1]
    padded = np.pad(bins, ((0, 0), (2, 2)))
    masses = sum(padded[:, i : i + 45] for i in range(5))
    centre = masses.argmax(axis=1)
    confidence = masses.max(axis=1)
    d = DEPTHS - (centre + 1)[:, None]
    near = bins * (np.abs(d) <= 3)
    depth = (near @ DEPTHS) / np.maximum(near.sum(1), 1e-12)
    return depth, confidence


@torch.inference_mode()
def predict(model, profile, mask):
    x = inputs(profile, mask)
    h, w = mask.shape
    x = F.pad(x, (0, w % 2, 0, h % 2))
    logits = model(x[None])[0, :, :h, :w].permute(1, 2, 0)[mask]
    return decode(logits.softmax(1).numpy())
