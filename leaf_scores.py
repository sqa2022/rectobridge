"""Compare each M7 chart against each Studio reading on the same CT rays."""

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

from leaf_rays import map_image
from radial_agreement import voluta

STEP = 4


def reference(turns, ink, tid, window, grid):
    v = voluta(turns, tid, True)
    with Image.open(ink / f"PHerc0139_t{tid:03d}.jpg") as im:
        raw = np.array(im.convert("L"))
    ys, xs = window.rays(grid, STEP)
    return map_image(v, raw, ys, xs, grid)


def downsample(ink, ok):
    """Smooth before decimation. A four-cell margin excludes edges and hole borders."""
    a = gaussian_filter(ink, 1.5)[::STEP, ::STEP]
    eligible = binary_erosion(ok[::STEP, ::STEP], iterations=4)
    return a, eligible


def correlation(a, b, mask):
    x, y = a[mask], b[mask]
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("Insufficient signal")
    return float(np.corrcoef(x, y)[0, 1])
