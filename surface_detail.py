"""Separate slow changes in ridge position from local curvature of the input grid."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from mates import table
from radial_agreement import voluta
from sheet_field import Field
from surface_fit import normals, record, safe_shift


def bend(q, n):
    valid = q[..., 2] > 0
    """Normal component of a local blur, attenuated at holes and sharp folds."""
    m = gaussian_filter(valid.astype("f"), 1)
    target = gaussian_filter(np.where(valid[..., None], q, 0), (1, 1, 0)) / np.maximum(
        m[..., None], 0.001
    )
    step = ((target - q) * n).sum(2)
    return np.where(valid & (m > 0.98), step / (1 + (step / 3) ** 2), 0).astype("f")


def lowpass(q, d):
    """Average the displacement over valid samples, leaving holes intact."""
    valid = q[..., 2] > 0
    m = gaussian_filter(valid.astype("f"), 2.5)
    return np.where(valid, gaussian_filter(d, 2.5) / np.maximum(m, 0.05), 0).astype("f")


def change(q, n, d, variant):
    if variant == "bend":
        return bend(q, n)
    if variant == "smooth":
        return lowpass(q, d)
    # A partial unsharp mask. Limit the correction when the surface curves sharply.
    detail = -0.35 * bend(q, n)
    if variant == "crisp":
        return detail
    if variant == "hybrid":
        return np.clip(lowpass(q, d) + detail, -3, 3)
    raise ValueError(variant)


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    field = Field(a.field, a.lib)
    rows = []
    for j in range(1, 119):
        mesh = voluta(a.turns, j, False)
        n = normals(mesh)
        name = f"t{j:03}.npy"
        d = np.load(a.fits / name)
        if d.shape != mesh.shape[:2] or not np.isfinite(d).all() or abs(d).max() > 3:
            raise ValueError(f"Invalid offsets for {name}")
        shift = safe_shift(mesh, n, change(mesh, n, d, a.variant))
        target = mesh + n * shift[..., None]
        rows.append(record(j, mesh, target, shift, field, a.output))
        if j % 10 == 0:
            print(j, flush=True)
    table(a.output / "turns.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("field", "lib", "turns", "fits", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--variant", choices=["bend", "smooth", "crisp", "hybrid"], default="hybrid"
    )
    run(p.parse_args())
