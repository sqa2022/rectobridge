"""Read three parallel CT sections at the centre of each bank."""

from itertools import product

import numpy as np

from join_scan import block, keys, sample
from layer_section import unit
from prepare import SIDE

# Distances in mm, section pixels 10 microns apart.
PLANES = (-0.12, 0.0, 0.12)
WIDTH = 1.2
DEPTH = 1.8


def frames(front, spacing):
    if not len(front.start):
        raise ValueError("No intact departure point")
    i = len(front.start) // 2
    p, d, n = front.start[i], front.direction[i], front.normal[i]
    basis = np.stack((d, unit(np.cross(n, d)), n))
    for point in (p, p + front.length * d):
        yield point / spacing, basis / spacing


def tiles(center, basis):
    """Cover each plane with small boxes, leaving oblique corners unread."""
    u, v = np.mgrid[-WIDTH:WIDTH:0.3, -DEPTH:DEPTH:0.3].reshape(2, -1)
    corners = np.array(list(product((-0.15, 0.15), (0, 0.3), (0, 0.3))))
    boxes = np.column_stack((np.zeros_like(u), u, v))[:, None] + corners
    xyz = center + boxes @ basis
    return keys(np.floor(xyz.min(1) - 1e-4), np.ceil(xyz.max(1) + 1e-4))


def read(folder, center, basis):
    indices = tiles(center, basis)
    lo = np.min(list(indices), axis=0) * SIDE
    shape = np.max(list(indices), axis=0) * SIDE + SIDE - lo
    box = np.zeros(shape, dtype=np.uint8)
    for k in indices:
        region = tuple(slice(i, i + SIDE) for i in np.array(k) * SIDE - lo)
        box[region] = block(folder / "_".join(map(str, k)))
    d, tangent, normal = basis
    u, v = np.arange(-120, 121) * 0.01, np.arange(-180, 181) * 0.01
    xyz = center + u[None, :, None] * tangent + v[:, None, None] * normal
    images = []
    for offset in PLANES:
        stack = [
            sample(box, xyz + (offset + shift) * d, lo[::-1])
            for shift in (-0.03, -0.015, 0, 0.015, 0.03)
        ]
        images.append(np.mean(stack, axis=0))
    return np.stack(images)


def depths(layers, center, basis, spacing, sign):
    """Estimate a depth for each intersecting surface at 80 micron intervals."""
    d, tangent, normal = basis * spacing
    columns = np.arange(0, 241, 8)
    line = center * spacing + (columns[:, None] - 120) * 0.01 * tangent
    points = np.vstack([line + offset * d for offset in PLANES])
    n = np.broadcast_to(normal, points.shape)
    outward = np.broadcast_to(d * sign, points.shape)
    rows = []
    for grid in layers:
        coarse = grid.intersect(points, n, outward, 0.26).reshape(3, -1)
        rows.append([np.interp(np.arange(241), columns, row) for row in coarse])
    return np.array(rows)
