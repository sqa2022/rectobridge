"""Remove short discontinuities in a phase trace and recenter it along its normals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
)
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from torch import nn
from torch.nn import functional as F

from front import angles
from march import unit
from next_layer import conv
from relax import links
from repair import read_mesh, write_mesh
from ripple import Surface, follow, sample, unwrap
from tracer import mask

WEIGHTS = Path(__file__).with_name("recenter.npz")


class Offset(nn.Module):
    """Predict a signed correction from a normal profile and three curvature scales."""

    def __init__(self, channels=36):
        super().__init__()
        self.local = nn.Sequential(conv(channels, 32, 1), conv(32, 24), conv(24, 24))
        self.area = nn.Sequential(
            nn.AvgPool2d(2), conv(24, 32), conv(32, 24), conv(24, 16)
        )
        self.out = nn.Sequential(conv(40, 32, 1), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        a = self.local(x)
        b = F.interpolate(
            self.area(a), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.out(torch.cat((a, b), dim=1))[:, 0]


def load(path=WEIGHTS):
    model = Offset()
    with np.load(path) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w})
    return model.eval()


def profiles(volume, grid, valid, region):
    normals = angles(grid, valid).reshape(grid.shape)
    p, n = grid[region], normals[region]
    offsets = np.arange(-15, 16, dtype="f4")
    out = np.empty((len(p), len(offsets)), np.uint8)
    for start in range(0, len(p), 3072):
        sl = slice(start, start + 3072)
        out[sl] = np.rint(5 * sample(volume, p[sl], n[sl], offsets))
    return out


def context(known, area):
    return binary_dilation(area, iterations=10) & (known | area)


def features(grid, known, area, counts):
    normals = angles(grid, known | area).reshape(grid.shape)
    support = context(known, area)
    x = np.zeros((*area.shape, 36), "f4")
    x[support, :31] = counts.astype("f4") * 0.6 - 0.6
    x[support, 31] = 1
    x[support & known, 32] = 1
    for i, r in enumerate((1.25, 3.0, 6.0)):
        w = gaussian_filter(support.astype("f4"), r)
        avg = gaussian_filter(grid * support[..., None], (r, r, 0)) / np.maximum(
            w[..., None], 0.01
        )
        h = np.sum((grid - avg) * normals, axis=-1)
        x[support, 33 + i] = np.clip(h[support] / (0.5 * r), -3, 3)
    return x, normals


@torch.inference_mode()
def recenter(volume, model, grid, known, area):
    window = find_objects(area.astype("u1"))[0]
    window = tuple(slice(max(0, b.start - 10), b.stop + 10) for b in window)
    k, s = known[window], area[window]
    points = grid[window]
    counts = profiles(volume, points, k | s, context(k, s))
    x, normals = features(points, k, s, counts)
    t = torch.from_numpy(x).permute(2, 0, 1)[None]
    offset = model(t)[0].numpy()
    out = grid.copy()
    out[window][s] += normals[s] * offset[s, None]
    return out


def edge_correction(grid, valid, pitch, axis):
    """Replace inconsistent edges with a consensus of nearby parallel edges."""
    edges = np.diff(grid, axis=axis)
    live = (valid[:, :-1] & valid[:, 1:]) if axis == 1 else (valid[:-1] & valid[1:])
    length = np.linalg.norm(edges, axis=-1)
    weight = live / (1 + ((length - pitch) / 1.25) ** 4)
    # Length catches a jump across layers. Direction also catches a fold
    # whose two endpoints still happen to be the right distance apart.
    for _ in range(2):
        mean = gaussian_filter(edges * weight[..., None], (2, 2, 0))
        residual = pitch * unit(mean) - edges
        weight = live / (1 + (np.linalg.norm(residual, axis=-1) / 2.5) ** 4)
    return (residual * (1 - weight[..., None])).reshape(-1, 3)


def straighten(grid, known, area, pitch):
    """Fit one displacement field to the proposed edge changes, fixing the rim."""
    valid = known | area
    a, b, grad = links(area.shape)
    free, live = area.ravel(), valid.ravel()
    use = (free[a] | free[b]) & live[a] & live[b]
    grad = grad[use][:, free]
    # links lists horizontal edges first, then vertical edges.
    change = np.vstack([edge_correction(grid, valid, pitch, axis) for axis in (1, 0)])
    system = grad.T @ grad + diags(np.full(free.sum(), 0.00015))
    delta = spsolve(system.tocsc(), grad.T @ change[use])
    out = grid.copy()
    out[area] += delta
    return out


def smooth_trace(volume, draft, known, area, pitch):
    """Undo sharp seams in a first pass, without applying a learned correction."""
    window = find_objects((known | area).astype("u1"))[0]
    k, s = known[window], area[window]
    out = draft.copy()
    local = straighten(draft[window], k, s, pitch)
    out[window] = unwrap(volume, local, k, s, 13.0, rounds=1)
    # Across a long free edge, little of the rim anchors the far end.
    # A second, damped update allows the tangent frame to turn gradually.
    if distance_transform_edt(~known)[area].max() > 0.8 * np.sqrt(area.sum()):
        local = straighten(out[window], k, s, pitch)
        second = unwrap(volume, local, k, s, 13.0, rounds=1)
        out[window] = 0.5 * out[window] + 0.5 * second
    return out


def refine(volume, model, draft, known, area, pitch):
    """Recover the local tangent directions, then seek the centre of the sheet."""
    surface = smooth_trace(volume, draft, known, area, pitch)
    out = recenter(volume, model, surface, known, area)
    if not np.isfinite(out[area]).all() or (out[area, 2] <= 0).any():
        raise ValueError("Unusable refinement")
    return out


def reconstruct(volume, grid, known, area, pitch, model):
    if not 4.9 <= pitch <= 5.3:
        raise ValueError("Use the fine PHerc0139 grid at about 5.1 voxels per cell")
    draft = follow(volume, grid, known, area, pitch)
    return refine(volume, model, draft, known, area, pitch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sheet", "known", "area", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    args = parser.parse_args()
    grid, meta = read_mesh(args.sheet, native=False)
    pitch = 1 / meta["scale"][0]
    if not np.isclose(pitch * meta["scale"][1], 1):
        parser.error("Rows and columns must have the same pitch")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    out = reconstruct(
        Surface(args.cache), grid, mask(args.known), mask(args.area), pitch, load()
    )
    write_mesh(args.out, out, meta, scale=meta["scale"][0])


if __name__ == "__main__":
    main()
