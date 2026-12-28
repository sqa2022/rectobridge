"""Use neighbouring CT profiles to estimate local depth, then audit held-out pixels."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from atlas_sample import SCANS
from mates import table


def offset(slab, train):
    """Penalise distant peaks. Average only votes from observed, textured sites."""
    d = np.arange(-4, 5, dtype="f4")[:, None, None]
    intensity = slab[6:15].astype("f4")
    peak = (intensity - 1.8 * d**2).argmax(0) - 4
    weight = train * np.minimum(np.ptp(intensity, axis=0), 50)
    support = gaussian_filter(weight, 5)
    shift = gaussian_filter(weight * peak, 5)
    return np.divide(
        shift, support, out=np.zeros_like(shift), where=support > 0.01
    ).astype("f4")


def sample(slab, shift):
    y, x = np.indices(shift.shape)
    j = np.floor(shift).astype(int)
    a = slab[j + 10, y, x].astype("f4")
    return a + (shift - j) * (slab[j + 11, y, x] - a)


def evaluate(slab, valid):
    if slab.shape != (21, *valid.shape) or valid.dtype != bool:
        raise ValueError("Expected one 21-plane field and its mask")
    y, x = np.indices(valid.shape)
    fold = (x // 16 + y // 16) % 2
    core = valid & (abs(2 * (x % 16) - 15) < 6) & (abs(2 * (y % 16) - 15) < 6)
    if not core.any():
        raise ValueError("No complete test cores")
    shifts = np.zeros(valid.shape, "f4")
    for k in range(2):
        test = (fold == k) & valid
        shifts[test] = offset(slab, valid & ~test)[test]
    a = slab[10][core]
    b = sample(slab, shifts)[core]
    return shifts, {
        "profiles": int(valid.sum()),
        "cores": int(core.sum()),
        "original": float(a.mean()),
        "adjusted": float(b.mean()),
        "dark_before": int((a < 70).sum()),
        "dark_after": int((b < 70).sum()),
        "mean_abs_shift": float(abs(shifts[core]).mean()),
    }


def predict(reader, slab):
    from leaves import infer

    result = infer(reader, slab)
    if result.shape != slab.shape[1:] or not np.isfinite(result).all():
        raise ValueError("Unexpected reader output")
    return result


def load(path):
    import torch
    from reader_v5 import load_reader

    torch.set_num_threads(2)
    return load_reader(str(path), "cpu")


def process(root, code, reader):
    with np.load(root / (code + ".npz")) as data:
        slab, mask = data["slab"], data["valid"]
        _, stats = evaluate(slab, mask)
        fields = {k: int(data[k]) for k in ("chart", "row", "column")}
    # Reader always sees the original 21 planes, including zero at holes.
    pred = predict(reader, slab)
    np.save(root / (code + "-ink.npy"), pred)
    return dict(
        scan=code,
        **fields,
        **stats,
        score_min=float(pred[mask].min()),
        score_max=float(pred[mask].max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    model = load(a.weights)
    table(a.root / "profiles.csv", [process(a.root, code, model) for code in SCANS])
