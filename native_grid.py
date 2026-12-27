"""Reconstruct a full native PHerc0139 grid from one control every eight rows and columns."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.sparse import diags
from scipy.sparse.linalg import cg
from torch import nn
from torch.nn import functional as F

from front import angles
from march import unit
from next_layer import conv
from repair import read_mesh, write_mesh
from ripple import Surface
from transport import equations, undo_view
from winding import SCALE, initialize

WEIGHTS = Path(__file__).with_name("native_grid.npz")
CHORDS = ((0, 1), (1, 1), (0, 2), (1, 2))
UNITS = (5, 2, 2, 3, 3)
DEPTH = 57
STEP = 8


def probes(grid, valid):
    """One probe per vertex plus one halfway along every supported edge."""
    normal = angles(grid, valid).reshape(grid.shape)
    index = np.arange(valid.size).reshape(valid.shape)
    points = [grid[valid]]
    directions = [normal[valid]]
    slots = [index[valid]]
    for axis in (0, 1):
        active = valid & np.roll(valid, -1, axis)
        np.moveaxis(active, axis, 0)[-1] = False
        points.append((grid[active] + np.roll(grid, -1, axis)[active]) * 0.5)
        directions.append(unit(normal[active] + np.roll(normal, -1, axis)[active]))
        slots.append(index[active] + (axis + 1) * valid.size)
    return np.concatenate(points), np.concatenate(directions), np.concatenate(slots)


def gather(volume, grid, valid):
    p, n, ids = probes(grid, valid)
    order = np.argsort(p[:, 2] // 128 * 10000 + p[:, 0] // 96 * 100 + p[:, 1] // 96)
    u = unit(np.cross(n, np.eye(3, dtype="f4")[np.argmin(abs(n), axis=1)]))
    v = np.cross(n, u)
    depth = np.arange(-28, 29, dtype="f4")[:, None]
    stencil = np.array([[0, 0], [3.4, 0], [-3.4, 0], [0, 3.4], [0, -3.4]], "f4")
    result = np.zeros((3 * valid.size, DEPTH), "u1")
    for i in range(0, len(order), 1024):
        take = order[i : i + 1024]
        line = (
            p[take, None]
            + stencil[:, 0:1] * u[take, None]
            + stencil[:, 1:] * v[take, None]
        )
        q = line[:, :, None] + depth * n[take, None, None]
        result[ids[take]] = volume.at(q).sum(1)
    return result.reshape(3, *valid.shape, DEPTH)


def curvature(grid, valid, normals):
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:

        def shift(x, d, dr=dr, dc=dc):
            return np.roll(x, (dr * d, dc * d), axis=(0, 1))

        ok = valid & shift(valid, 1) & shift(valid, -1)
        if dr:
            ok[[0, -1]] = False
        if dc:
            ok[:, [0, -1]] = False
        delta = shift(grid, 1) + shift(grid, -1) - 2 * grid
        yield np.where(ok, ((delta * normals).sum(-1) * 0.4).clip(-3, 3), 0)


def features(grid, valid, pins, lines):
    if (
        lines.shape != (3, *valid.shape, DEPTH)
        or lines.dtype != np.uint8
        or lines.max() > 5
    ):
        raise ValueError("Expected 57 counts from five rays at each probe")
    normals = angles(grid, valid).reshape(grid.shape)
    above = np.roll(lines[1], 1, axis=0)
    left = np.roll(lines[2], 1, axis=1)
    above[0] = left[:, 0] = 0
    profile = np.stack([lines[0], above, lines[1], left, lines[2]], axis=2)
    geometry = np.stack([valid, pins, *curvature(grid, valid, normals)], -1)
    x = np.concatenate(
        [profile.reshape(*valid.shape, -1) * np.float32(0.2), geometry], -1
    )
    return torch.from_numpy(x.astype("f4", copy=False)), normals


class GridNet(nn.Module):
    def __init__(self, outputs=10):
        super().__init__()
        self.first = nn.Sequential(conv(291, 72, 1), conv(72, 48, 1), conv(48, 48))
        self.mix = nn.Sequential(conv(48, 48), conv(48, 48), conv(48, 48))
        self.deep = nn.Sequential(
            nn.AvgPool2d(2), conv(48, 56), conv(56, 56), conv(56, 48)
        )
        self.end = nn.Sequential(
            conv(144, 72, 1), conv(72, 64, 1), nn.Conv2d(64, outputs, 1)
        )

    def forward(self, x):
        a = self.first(x)
        b = self.mix(a)
        c = F.interpolate(
            self.deep(b), a.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.end(torch.cat([a, b, c], 1))


def load(path=WEIGHTS):
    net = GridNet()
    with np.load(path) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w})
    return net.eval()


def view(x, turn, transpose, reverse):
    """The four edge probes change places as a chart rotates."""
    rays = x[..., :285].reshape(*x.shape[:2], 5, DEPTH)
    geometry = x[..., 285:].clone()
    if transpose:
        rays = rays.transpose(0, 1)[:, :, [0, 3, 4, 1, 2]]
        geometry = geometry.transpose(0, 1)[..., [0, 1, 3, 2, 4, 5]]
    if turn:
        rays = rays.flip((0, 1))[:, :, [0, 2, 1, 4, 3]]
        geometry = geometry.flip((0, 1))
    if reverse:
        rays = rays.flip(-1)
        geometry[..., 2:] *= -1
    return torch.cat((rays.flatten(-2), geometry), -1).permute(2, 0, 1)[None]


@torch.inference_mode()
def estimate(net, x):
    values, noise = [], []
    for j in range(8):
        transpose, turn = bool(j & 1), bool(j & 2)
        reverse = transpose ^ bool(j & 4)
        raw = net(view(x, turn, transpose, reverse))[0]
        z, s = undo_view(
            raw[:5], F.softplus(raw[5:]) + 0.085, transpose, turn, reverse, CHORDS
        )
        values.append(z.numpy())
        noise.append(s.numpy())
    z = np.stack(values)
    w = np.stack(noise)
    units = np.asarray(UNITS, "f4")[:, None, None]
    mean = (z / w).sum(0) / (1 / w).sum(0)
    var = (w * w + (z - mean) ** 2).mean(0)
    return mean * units, np.sqrt(var) * units


def fit(valid, pins, values, noise, edits=None):
    free = valid & ~pins
    prec = noise[1:].clip(0.3, 6) ** -2.3
    level = 0.01 / noise[0].ravel().clip(0.5, 12) ** 2.3
    matrix, rhs = equations(values, pins, free, CHORDS, prec, level)
    q = np.zeros(valid.shape, "f4")
    if edits:
        for (i, j), depth in edits.items():
            if not (
                0 <= i < len(q)
                and 0 <= j < q.shape[1]
                and free[i, j]
                and np.isfinite(depth)
            ):
                raise ValueError(
                    "Corrections must select a free, valid point and a finite depth"
                )
            q[i, j] = depth
        # Substitute exact correction heights before solving for the rest.
        open_cells = free.copy()
        i, j = zip(*edits)
        open_cells[i, j] = False
        solve = open_cells[free]
        rhs = (rhs - matrix @ q[free])[solve]
        matrix = matrix[solve][:, solve]
        free = open_cells
    if free.any():
        heights, info = cg(
            matrix, rhs, M=diags(1 / matrix.diagonal()), rtol=1e-5, maxiter=700
        )
        if info or not np.isfinite(heights).all():
            raise ValueError("Height solve failed")
        q[free] = heights
    return q


def review_order(valid, pins, noise, budget, edited=()):
    """Select spatially separated regions of high predicted uncertainty."""
    score = gaussian_filter(noise[0] * valid, 1.65)
    score[~valid | pins] = -np.inf
    keep = np.zeros_like(valid)
    for y, x in edited:
        keep[max(0, y - 5) : y + 6, max(0, x - 5) : x + 6] = True
    for i in np.argsort(-score.ravel()):
        y, x = divmod(int(i), valid.shape[1])
        if budget <= 0 or score[y, x] == -np.inf:
            break
        if keep[y, x]:
            continue
        keep[max(0, y - 5) : y + 6, max(0, x - 5) : x + 6] = True
        yield y, x
        budget -= 1


def apply(base, valid, normals, height):
    result = base.copy()
    result[valid] += height[valid, None] * normals[valid]
    if not np.isfinite(result).all() or (result[valid, 2] <= 0).any():
        raise ValueError("Invalid proposed coordinates")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    parser.add_argument(
        "--probes",
        type=Path,
        help="Replay a saved control grid with its m7 profiles offline",
    )
    parser.add_argument("--edits", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--budget", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    controls, meta = read_mesh(args.controls, native=False)
    if not np.allclose(meta["scale"], SCALE / STEP, rtol=0.001):
        parser.error(
            "Supply a PHerc0139 control grid at one point per eight native intervals"
        )
    base, valid, pins = initialize(controls, STEP)
    if args.probes:
        with np.load(args.probes) as pack:
            if not np.array_equal(controls, pack["pins"]):
                parser.error("The saved profiles belong to a different control grid")
            lines = pack["lines"]
    else:
        lines = gather(Surface(args.cache), base, valid)
    x, normals = features(base, valid, pins, lines)
    z, w = estimate(load(), x)
    edits = {}
    if args.edits:
        with args.edits.open(newline="") as f:
            for r in csv.DictReader(f):
                key = int(r["row"]), int(r["col"])
                if key in edits:
                    parser.error("Repeated correction")
                edits[key] = float(r["height"])
    depth = fit(valid, pins, z, w, edits)
    mesh = apply(base, valid, normals, depth)
    if args.review:
        with args.review.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["row", "col", "height", "x", "y", "z", "nx", "ny", "nz", "uncertainty"]
            )
            for y, x in review_order(valid, pins, w, args.budget, edits):
                writer.writerow(
                    [y, x, depth[y, x], *mesh[y, x], *normals[y, x], w[0, y, x]]
                )
    write_mesh(args.output, mesh, meta, scale=SCALE)


if __name__ == "__main__":
    main()
