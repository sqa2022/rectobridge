"""Trace papyrus with a learned field of relative height changes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, distance_transform_edt, find_objects
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from torch import nn
from torch.nn import functional as F

from front import spread
from next_layer import conv
from recenter import context, features, profiles, smooth_trace
from repair import read_mesh, write_mesh
from ripple import Surface, follow, travel
from tracer import mask

WEIGHTS = Path(__file__).with_name("transport.npz")
# height, then row and column differences, first at one step, then five
SCALES = (2.8, 0.45, 0.45, 1.5, 1.5)
EDGES = ((0, 1), (1, 1), (0, 5), (1, 5))


class Tilt(nn.Module):
    """Estimate five signed measurements and their local noise scales."""

    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(conv(28, 32, 1), conv(32, 32), conv(32, 32))
        self.context = nn.Sequential(
            nn.AvgPool2d(2), conv(32, 40), conv(40, 40), conv(40, 32)
        )
        self.broad = nn.Sequential(
            nn.AvgPool2d(2), conv(32, 32), conv(32, 32), conv(32, 24)
        )
        self.end = nn.Sequential(conv(88, 40, 1), conv(40, 32), nn.Conv2d(32, 10, 1))

    def forward(self, x):
        def expand(z):
            return F.interpolate(
                z, size=x.shape[-2:], mode="bilinear", align_corners=False
            )

        local = self.start(x)
        nearby = self.context(local)
        broad = self.broad(nearby)
        return self.end(torch.cat((local, expand(nearby), expand(broad)), 1))


def load(path=WEIGHTS):
    net = Tilt()
    with np.load(path) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data})
    return net.eval()


def undo_view(values, noise, transpose, turn, invert, chords=EDGES):
    """Map directed chords back to their starting vertex in the input grid."""
    if invert:
        values = -values
    if turn:
        values = values.flip((1, 2))
        noise = noise.flip((1, 2))
        for j, (axis, h) in enumerate(chords, 1):
            # The former end is now the start, and the sign changes.
            values[j] = -values[j].roll(-h, axis)
            noise[j] = noise[j].roll(-h, axis)
    if transpose:
        order = [0, 2, 1, 4, 3]
        values = values[order].transpose(1, 2)
        noise = noise[order].transpose(1, 2)
    return values, noise


@torch.inference_mode()
def measure(net, x):
    channels = np.concatenate([x[..., 4:27], x[..., 31:]], axis=-1)
    original = torch.from_numpy(channels).permute(2, 0, 1)[None]
    values, scales = [], []
    for turn in (False, True):
        for transpose in (False, True):
            a = original
            if transpose:
                # Swapping the row and column axes reverses the normal.
                a = a.transpose(2, 3)
                a = torch.cat((a[:, :23].flip(1), a[:, 23:25], -a[:, 25:]), 1)
            if turn:
                a = a.flip((2, 3))
            pred = net(a)[0]
            z, w = undo_view(
                pred[:5], F.softplus(pred[5:]) + 0.07, transpose, turn, transpose
            )
            values.append(z.numpy())
            scales.append(w.numpy())
    w = np.stack(scales)
    z = np.stack(values)
    mean = np.average(z, axis=0, weights=1 / w)
    scale = np.asarray(SCALES, "f4")[:, None, None]
    # Uncertainty includes the disagreement between the four views.
    return mean * scale, np.sqrt(np.mean(w**2 + (z - mean) ** 2, axis=0)) * scale


def constraints(values, noise, known, area):
    """Assemble the weighted incidence energy for a single normal displacement field."""
    precision = noise[1:].clip(0.1, 3) ** -2.5
    level = 0.2 / noise[0].ravel().clip(0.3, 8) ** 2.5
    return equations(values, known, area, EDGES, precision, level)


def equations(values, known, area, chords, precision, diagonal):
    """Normal equations on free vertices of the chart. Chords must stay inside it."""
    valid = known | area
    ids = np.arange(area.size).reshape(area.shape)
    edges = []
    for j, (axis, h) in enumerate(chords, 1):
        if area.shape[axis] <= h:
            continue
        left = (
            (slice(None, -h), slice(None))
            if axis == 0
            else (slice(None), slice(None, -h))
        )
        right = (
            (slice(h, None), slice(None))
            if axis == 0
            else (slice(None), slice(h, None))
        )
        # A long chord cannot carry evidence across a blank strip.
        contiguous = np.lib.stride_tricks.sliding_window_view(
            valid, h + 1, axis=axis
        ).all(-1)
        live = contiguous & (area[left] | area[right])
        w = precision[j - 1][left][live]
        edges.append((ids[left][live], ids[right][live], w, values[j][left][live]))
    if not edges:
        raise ValueError("The request needs a two-dimensional grid")
    a, b, w, delta = map(np.concatenate, zip(*edges))
    rhs = diagonal * values[0].ravel()
    differences = coo_matrix((-w, (a, b)), (area.size, area.size)).tocsr()
    degree = np.bincount(a, w, area.size) + np.bincount(b, w, area.size)
    lhs = differences + differences.T + diags(degree + diagonal)
    rhs = (
        rhs
        + np.bincount(b, w * delta, area.size)
        - np.bincount(a, w * delta, area.size)
    )
    free = area.ravel()
    return lhs[free][:, free].tocsr(), rhs[free]


def integrate(values, noise, known, area):
    """Fit the heights and slopes together. Approved offsets remain exactly zero."""
    system, rhs = constraints(values, noise, known, area)
    change, status = cg(
        system, rhs, M=diags(1 / system.diagonal()), rtol=1e-5, maxiter=500
    )
    if status != 0 or not np.isfinite(change).all():
        raise ValueError("Unstable surface correction")
    result = np.zeros_like(area, dtype="f4")
    result[area] = change
    return result


def collar(known, area):
    """Widen free sides of a rectangular request by up to 7% of its linear size."""
    rows, cols = find_objects(area.astype("u1"))[0]
    out = np.zeros_like(area)
    if not area[rows, cols].all() or binary_fill_holes(known)[area].any():
        return out
    limit = int(np.ceil(np.sqrt(area.sum()) * 0.07))
    width = np.ceil(distance_transform_edt(~known) * 0.07).astype(int)
    for k, w, m, a, b in [
        (known, width, out, rows, cols),
        (known.T, width.T, out.T, cols, rows),
    ]:
        for sign, edge in [(-1, a.start), (1, a.stop - 1)]:
            for step in range(1, limit + 1):
                i = edge + sign * step
                if not 0 <= i < len(k) or k[i, b].any():
                    break
                m[i, b] = w[edge, b] >= step
    return out


def widen(volume, q, known, area, pitch):
    extra = collar(known, area)
    if not extra.any():
        return q
    fixed = known | area
    box = find_objects((fixed | extra).astype("u1"))[0]
    tail = spread(
        volume,
        q[box],
        fixed[box],
        extra[box],
        pitch,
        13.0,
        width=1.6,
        snap=0.28,
        step=travel,
    )
    out = q.copy()
    out[box][extra[box]] = tail[extra[box]]
    return out


def correct(volume, net, surface, known, area):
    window = find_objects(area.astype("u1"))[0]
    window = tuple(slice(max(0, b.start - 10), b.stop + 10) for b in window)
    k, s = known[window], area[window]
    g = surface[window]
    counts = profiles(volume, g, k | s, context(k, s))
    x, normals = features(g, k, s, counts)
    values, noise = measure(net, x)
    shift = integrate(values, noise, k, s)
    q = surface.copy()
    q[window][s] += normals[s] * shift[s, None]
    return q


def trace(volume, net, seed, known, area, pitch, *, extra=False):
    if not 4.9 <= pitch <= 5.3:
        raise ValueError("Use a fine grid at about 5.1 voxels per cell")
    draft = follow(volume, seed, known, area, pitch)
    start = smooth_trace(volume, draft, known, area, pitch)
    q = correct(volume, net, start, known, area)
    if extra:
        q = widen(volume, q, known, area, pitch)
    if not np.isfinite(q).all() or (q[area, 2] <= 0).any():
        raise ValueError("Unusable trace")
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sheet", "known", "area", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    parser.add_argument(
        "--extra", action="store_true", help="Also trace a narrow margin on open sides"
    )
    args = parser.parse_args()
    grid, meta = read_mesh(args.sheet, native=False)
    if not np.isclose(*meta["scale"]):
        parser.error("Row and column pitch must match")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    q = trace(
        Surface(args.cache),
        load(),
        grid,
        mask(args.known),
        mask(args.area),
        1 / meta["scale"][0],
        extra=args.extra,
    )
    write_mesh(args.out, q, meta, scale=meta["scale"][0])


if __name__ == "__main__":
    main()
