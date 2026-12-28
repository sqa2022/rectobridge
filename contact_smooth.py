"""Regularize pointwise M7 offsets in the local UV frame."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

from repair import write_mesh
from rim import SCROLLS
from turn_test import reference


def regularize(anchor, fit, rim):
    """One binomial pass over residuals. Keep the anchor's support fixed."""
    if (
        anchor.shape != fit.shape
        or anchor.shape != rim.shape
        or not np.array_equal(anchor[..., 2] > 0, fit[..., 2] > 0)
    ):
        raise ValueError("Mismatched grids")
    delta = fit - anchor
    for axis in (0, 1):
        delta = convolve1d(delta, [0.25, 0.5, 0.25], axis=axis, mode="constant")
    # Carry a quarter of the cubic detail on common interior nodes only.
    out = anchor.copy()
    for start in range(0, len(out), 128):
        sl = slice(start, start + 128)
        a = anchor[sl]
        good = a[..., 2] > 0
        extra = rim[sl] - a
        common = (
            good
            & (rim[sl, ..., 2] > 0)
            & (np.einsum("...i,...i->...", extra, extra) < 16)
        )
        delta[sl][common] += 0.25 * extra[common]
        out[sl][good] += delta[sl][good]
    return out


def smooth(anchors, contact, rim, output, workers=1):
    def one(t):
        name = f"PHerc0139_t{t:03}"
        grid = regularize(*(reference(f, name) for f in (anchors, contact, rim)))
        scan, um, pitch, _ = SCROLLS["PHerc0139"]
        write_mesh(
            output / name, grid, {"volume_id": scan, "voxel_size": um}, scale=2 / pitch
        )
        return t

    with ThreadPoolExecutor(workers) as pool:
        for t in pool.map(one, SCROLLS["PHerc0139"][3]):
            if t % 10 == 0:
                print("regularized", t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("anchors", "contact", "rim", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    smooth(**vars(p.parse_args()))
