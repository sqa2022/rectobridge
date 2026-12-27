"""Combine two readings only where they refer to the same part of the sheet."""

import numpy as np
from scipy.ndimage import map_coordinates

from leaf_scores import correlation, downsample


def blend(seed, fit, first, second):
    """Use only the new read if the old trace is missing or four voxels away."""
    y, x = np.indices(second["ink"].shape, dtype="f4")
    gap = map_coordinates(abs(seed - fit), (y / 4, x * 3 / 14), order=1, cval=np.nan)
    weight = 0.75 * np.clip((4 - np.nan_to_num(gap, nan=4.0)) / 3, 0, 1)
    weight[~first["ok"]] = 0
    return weight * first["ink"] + (1 - weight) * second["ink"]


def mix(raw, fit, j, seed, radius):
    name = f"chart-{j:04}.npz"
    with np.load(raw / name) as first, np.load(fit / name) as second:
        return blend(seed, radius, first, second), second["ok"]


def assessment(pred, ok, page):
    v, m = downsample(pred, ok)
    observed = m & np.isfinite(page["studio"])
    common = page["seed_valid"] & observed
    return {
        "blend": correlation(v, page["studio"], common),
        "blend_full": correlation(v, page["studio"], observed),
    }
