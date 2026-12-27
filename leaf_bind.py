"""Fit an ordered stack of nearby radial charts to M7 and CT. No reference meshes."""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
from scipy.optimize import minimize

from leaves import CHARTS, ROOT, SCAN, Window
from radial import decode, sheets

FIRST = 1240
LAST = 1740


def lattice(window, grid):
    z0 = grid.first_z + window.row * grid.dz
    if grid.dz % 3:
        raise ValueError("Use a multiple of three for the Z step")
    z = z0 + np.arange(window.rows * 3 + 1) * (grid.dz // 3)
    theta = (
        (window.column + np.arange(window.columns * 3 + 1) / 3)
        * 2
        * np.pi
        / grid.angles
    )
    return z, theta


def seeds(archive, window, numbers):
    """Keep chart holes at zero. Order goes from the core towards the exterior."""
    ids = list(numbers)
    found = {}
    for j, (grid, _, p) in enumerate(sheets(archive)):
        if j not in ids:
            continue
        h, w = p.radius.shape
        y, x = p.row - window.row, p.column - window.column
        seed = np.zeros((window.rows + 1, window.columns + 1))
        top, left = max(0, y), max(0, x)
        bottom, right = min(y + h, len(seed)), min(x + w, seed.shape[1])
        if bottom <= top or right <= left:
            raise ValueError(f"Chart {j} outside crop")
        seed[top:bottom, left:right] = (
            p.radius[top - y : bottom - y, left - x : right - x] / 8
        )
        if not seed.any():
            raise ValueError(f"Empty seed {j}")
        found[j] = seed
    return np.stack([found[j] for j in ids])


def sample(root, grid, window, m7=False, blocks=None):
    """Read just the Z slices used by the fit. Absent bricks contribute zero."""
    z, theta = lattice(window, grid)
    rad = np.arange(FIRST, LAST)
    x = grid.cx + np.sin(theta[:, None]) * rad
    y = grid.cy + np.cos(theta[:, None]) * rad
    x0, x1 = int(x.min()), int(x.max()) + 2
    y0, y1 = int(y.min()), int(y.max()) + 2
    side = 192 if m7 else 128
    out = np.zeros((len(z), *x.shape), "u1")
    for bz in np.unique(z // side):
        use = np.where(z // side == bz)[0]
        buf = np.zeros((len(use), y1 - y0, x1 - x0), "u1")
        for by in range(y0 // side, (y1 - 1) // side + 1):
            for bx in range(x0 // side, (x1 - 1) // side + 1):
                file = root / f"{bz}_{by}_{bx}"
                if blocks is not None and file.name not in blocks:
                    continue
                if not file.is_file():
                    if blocks is not None:
                        raise FileNotFoundError(file)
                    continue
                brick = (
                    decode(file) if m7 else np.fromfile(file, "u1").reshape((side,) * 3)
                )
                u, v = bx * side, by * side
                a, b = max(u, x0), min(u + side, x1)
                c, d = max(v, y0), min(v + side, y1)
                buf[:, c - y0 : d - y0, a - x0 : b - x0] = brick[
                    z[use] % side, c - v : d - v, a - u : b - u
                ]
        for i, k in enumerate(use):
            out[k] = ndi.map_coordinates(buf[i], (y - y0, x - x0), order=1)
    return out


def profiles(cache, masks, grid, window):
    blocks = [
        line.split()[-1].split("/")
        for line in (ROOT / "leaf-inputs.txt").read_text().splitlines()
    ]

    def names(key):
        return {p[1] for p in blocks if p[0] == key}

    return sample(cache, grid, window, False, names("cache")), sample(
        masks, grid, window, True, names("m7")
    )


def penalty(x, g, k, axis, order=1, sigma=None):
    """Accumulate the energy and adjoint of a first or second difference."""
    a = np.diff(x, n=order, axis=axis)
    if sigma is None:
        # A hinge only where neighbouring sheets almost touch or cross.
        a = np.minimum(a - 6, 0)
        grad = k * a
        cost = k * 0.5 * np.sum(a * a)
    else:
        norm = np.sqrt(1 + (a / sigma) ** 2)
        grad = k * (a / norm)
        cost = k * np.sum((norm - 1) * sigma**2)
    z = np.moveaxis(g, axis, 0)
    v = np.moveaxis(grad, axis, 0)
    if order == 1:
        z[1:] += v
        z[:-1] -= v
    else:
        z[2:] += v
        z[:-2] += v
        z[1:-1] -= 2 * v
    return cost


def energy(v, data):
    x = v.reshape(data.shape)
    err = np.where(data > 0, x - data, 0.0)
    norm = np.sqrt(1 + (err / 6) ** 2)
    g = err / norm
    cost = np.sum((norm - 1) * 36)
    cost += penalty(x, g, 5.0, 0)
    cost += penalty(x, g, 0.03, 0, 2, 4.0)
    gaps = np.diff(x, axis=0)
    for axis in (1, 2):
        cost += penalty(x, g, 0.03, axis, 1, 4.0) + penalty(x, g, 0.45, axis, 2, 3.0)
        adj = np.zeros_like(gaps)
        cost += penalty(gaps, adj, 0.35, axis, 1, 3.0)
        g[1:] += adj
        g[:-1] -= adj
    return cost, g.ravel()


def calibrate(data):
    filled = []
    for page in data:
        index = ndi.distance_transform_edt(
            page == 0, return_indices=True, return_distances=False
        )
        filled.append(page[tuple(index)])
    fit = minimize(
        energy,
        np.stack(filled).ravel(),
        args=(data,),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "maxcor": 6},
    )
    if not np.isfinite(fit.fun):
        raise ValueError("Nonfinite coarse fit")
    return fit.x.reshape(data.shape)


def dense(a):
    y, x = np.indices(((a.shape[1] - 1) * 3 + 1, (a.shape[2] - 1) * 3 + 1), dtype="f")
    return np.stack(
        [ndi.map_coordinates(b, (y / 3, x / 3), order=1) for b in a]
    ).astype("f")


def shifts(ct, axis):
    """Subvoxel block match between adjacent rays, over a 3 by 13 strip."""
    a, b = (ct[:-1], ct[1:]) if axis == 0 else (ct[:, :-1], ct[:, 1:])
    size = (1, 3, 13) if axis == 0 else (3, 1, 13)
    best = np.full(a.shape, np.inf, "f")
    win = np.zeros_like(a)
    prev = np.zeros_like(a)
    before = np.zeros_like(a)
    after = np.zeros_like(a)
    for k in range(-6, 7):
        moved = np.roll(b, -k, axis=2)
        score = ndi.uniform_filter(np.minimum(np.square(a - moved), 5000.0), size=size)
        score += 4 * k * k
        better = score < best
        next_to_best = win == k - 1
        after[next_to_best] = score[next_to_best]
        before[better] = prev[better]
        after[better] = np.inf
        win[better] = k
        np.minimum(best, score, out=best)
        prev = score
    ok = (abs(win) <= 5) & (after + before > 2 * best + 0.1)
    win[ok] += 0.5 * (before[ok] - after[ok]) / (before[ok] + after[ok] - 2 * best[ok])
    return win.astype("f2")


def at(field, radius):
    """Linear interpolation on the radius axis of a (Z, angle, radius) field."""
    r = np.clip(radius - FIRST, 0, field.shape[-1] - 1.01)
    row = np.arange(field.shape[0])[None, :, None]
    col = np.arange(field.shape[1])[None, None, :]
    k = r.astype("i4")
    a = field[row, col, k].astype("f4")
    b = field[row, col, k + 1].astype("f4")
    return a + (r - k) * (b - a)


def adjoint(v, axis):
    a = np.moveaxis(v, axis, 0)
    out = np.zeros((len(a) + 1, *a.shape[1:]), "f")
    out[1:] += a
    out[:-1] -= a
    return np.moveaxis(out, 0, axis)


def inverse(shape, damping, stiffness):
    # Free boundary conditions on all three axes.
    turn, y, x = [2 - 2 * np.cos(np.pi * np.arange(n, dtype="f4") / n) for n in shape]
    freq = y[:, None] + x
    return 1 / (freq + 0.2 * freq**2 + (damping + stiffness * turn[:, None, None]))


def step_gradient(slope, r, axis):
    part = r[:, :-1] if axis == 1 else r[:, :, :-1]
    s = at(slope, part)
    s = 0.35 * s + 0.65 * ndi.gaussian_filter(s, (0, 1.05, 1.05))
    return 0.83 * s + 0.17 * np.diff(r, axis=axis)


def integrate(data, guess, slopes, potential, steps=88):
    """Alternate local slope estimates with a damped Poisson solve on the stack."""
    r = dense(guess)
    known = dense((data > 0).astype("f")) > 0.999
    anchor = dense(data)
    damping = 0.14
    stiffness = 0.06
    f = inverse(r.shape, damping, stiffness)
    for _ in range(steps):
        sy = step_gradient(slopes[0], r, 1)
        sx = step_gradient(slopes[1], r, 2)
        rhs = adjoint(sy, 1)
        rhs[:, :, 1:] += sx
        rhs[:, :, :-1] -= sx
        gap = np.diff(r, axis=0)
        expected = np.maximum(gap, 8.0) + 0.04 * np.maximum(12 - gap, 0.0)
        expected = ndi.gaussian_filter(expected, (0, 1.5, 1.5))
        rhs += stiffness * adjoint(expected, 0)
        rhs += damping * r
        rhs += np.where(
            known, 0.004 * (anchor - r) / np.sqrt(1 + ((anchor - r) / 3) ** 2), 0.0
        )
        rhs += 0.06 * (at(potential, r + 1.5) - at(potential, r - 1.5))
        v = idctn(dctn(rhs) * f)
        r = (r + 0.77 * np.clip(v - r, -2.0, 2.0)).astype("f4")
    return r


def solve(data, ct, mask):
    if ct.shape != mask.shape or ct.shape[:2] != dense(data).shape[1:]:
        raise ValueError("Profile shape mismatch")
    guess = calibrate(data)
    image = ndi.gaussian_filter1d(ct.astype("f4"), 0.85, 2)
    slopes = [shifts(image, axis) for axis in (0, 1)]
    v = ndi.gaussian_filter1d(np.minimum(ct.astype("f") / 135, 1), 1.2, 2)
    p = ndi.gaussian_filter1d(mask / np.float32(255), 1.1, 2)
    p += 0.43 * (np.roll(v, -1, axis=2) - np.roll(v, 4, axis=2))
    r = integrate(data, guess, slopes, p)
    if not np.all(np.diff(r, axis=0) > 0):
        raise ValueError("Sheet crossing remains. Inspect the seed order.")
    # Never use the rolled borders of the profile matcher.
    if r.min() < FIRST + 14 or r.max() > LAST - 15:
        raise ValueError("Stack too close to profile boundary")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("masks", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    window = Window()
    grid = next(sheets(SCAN))[0]
    data = seeds(SCAN, window, CHARTS.values())
    ct, mask = profiles(args.cache, args.masks, grid, window)
    r = solve(data, ct, mask)
    print("Minimum gap in voxels", np.diff(r, axis=0).min())
    with args.out.open("xb") as f:
        np.save(f, r)


if __name__ == "__main__":
    main()
