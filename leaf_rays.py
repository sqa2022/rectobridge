"""Sample an arbitrary ordered XYZ mesh on the rays used to render a stack."""

import numpy as np
from scipy.ndimage import map_coordinates


def corners(image):
    return (image[:-1, :-1], image[:-1, 1:], image[1:, 1:], image[1:, :-1])


def candidates(mesh, ys, xs, cx, cy):
    """Enumerate rays within the height and angular bounds of a complete quad."""
    phi = np.arctan2(mesh[..., 0].astype("f8") - cx, mesh[..., 1].astype("f8") - cy)
    phi = xs[0] + (phi - xs[0] + np.pi) % (2 * np.pi) - np.pi
    z = corners(mesh[..., 2])
    t = corners(phi)
    zmin, zmax = np.minimum.reduce(z), np.maximum.reduce(z)
    tmin, tmax = np.minimum.reduce(t), np.maximum.reduce(t)
    ok = (
        (zmin > 0)
        & (zmax >= ys[0])
        & (zmin <= ys[-1])
        & (tmax >= xs[0])
        & (tmin <= xs[-1])
        & (tmax - tmin < np.pi)
    )
    src = np.stack(np.where(ok), 1)
    y0 = np.searchsorted(ys, zmin[ok] - 1.0e-5)
    y1 = np.searchsorted(ys, zmax[ok] + 1.0e-5, "right")
    x0 = np.searchsorted(xs, tmin[ok] - 1.0e-8)
    x1 = np.searchsorted(xs, tmax[ok] + 1.0e-8, "right")
    size = (x1 - x0) * (y1 - y0)
    if size.sum() > 4_000_000:
        raise ValueError("Use a smaller angular window")
    ix = np.repeat(np.arange(len(src)), size)
    a = np.arange(len(ix)) - (np.cumsum(size) - size)[ix]
    yi = y0[ix] + a // (x1 - x0)[ix]
    xi = x0[ix] + a % (x1 - x0)[ix]
    return ok, src, ix, yi, xi


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def transfer(mesh, ys, xs, cx, cy):
    """Return radius and fractional mesh address for unambiguous ray hits."""
    if not (
        0 < xs[-1] - xs[0] < np.pi
        and (np.diff(xs) > 0).all()
        and (np.diff(ys) > 0).all()
    ):
        raise ValueError("Use ordered rays spanning less than half a turn")
    ok, src, ix, yi, xi = candidates(mesh, ys, xs, cx, cy)
    ray = np.stack([np.sin(xs[xi]), np.cos(xs[xi]), np.zeros(len(ix))], 1)
    center = np.stack([np.full(len(ix), cx), np.full(len(ix), cy), ys[yi]], 1)
    base, b, c, d = (arr[ok].astype("f8") for arr in corners(mesh))
    results = []
    # Möller–Trumbore on the two faces sharing the NW–SE diagonal.
    for extra, direction in ((b, [0, 1]), (d, [1, 0])):
        e = (extra - base)[ix]
        f = (c - base)[ix]
        u = np.cross(ray, f)
        det = dot(u, e)
        g = center - base[ix]
        w = np.cross(g, e)
        with np.errstate(invalid="ignore", divide="ignore"):
            k = dot(g, u) / det
            l = dot(ray, w) / det
            r = dot(f, w) / det
        good = (
            (k >= -1.0e-8)
            & (l >= -1.0e-8)
            & (k + l <= 1.00000001)
            & (r > 0)
            & np.isfinite(r)
        )
        coord = src[ix[good]] + l[good, None] + k[good, None] * np.array(direction)
        results.append((yi[good], xi[good], r[good], coord))
    yy, xx, r, uv = map(np.concatenate, zip(*results, strict=True))
    shape = (len(ys), len(xs))
    lo = np.full(shape, np.inf)
    hi = np.full(shape, -np.inf)
    np.minimum.at(lo, (yy, xx), r)
    np.maximum.at(hi, (yy, xx), r)
    coord = np.zeros((*shape, 2))
    coord[yy, xx] = uv
    # Coincident hits on a shared edge are one intersection.
    good = (hi - lo < 1.0e-3) & (hi > 0)
    return np.where(good, hi, np.nan), coord


def map_image(mesh, image, ys, xs, grid):
    radius, uv = transfer(mesh, ys, xs, grid.cx, grid.cy)
    if tuple(np.array(mesh.shape[:2]) * 4) != image.shape:
        raise ValueError("Wrong VOLUTA pixel grid")
    ink = map_coordinates(255.0 - image, 4 * uv.transpose(2, 0, 1), order=1)
    return np.where(np.isfinite(radius), ink, np.nan), radius
