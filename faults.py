"""Rank likely folds and sheet changes before opening the ink images."""

import csv
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import maximum_filter, uniform_filter

from rim import SCROLLS
from turn_test import reference


def square(v):
    return np.einsum("...k,...k->...", v, v)


def bending(xyz, pitch):
    """An isolated turn of the tangent is more suspicious than uniform tilt."""
    valid = xyz[..., 2] > 0
    score = np.zeros(valid.shape, "f4")
    for q, ok, target in (
        (xyz, valid, score),
        (xyz.transpose(1, 0, 2), valid.T, score.T),
    ):
        for gap in (1, 3):
            if q.shape[1] < 2 * gap + 1:
                continue
            left = q[:, gap:-gap] - q[:, : -2 * gap]
            right = q[:, 2 * gap :] - q[:, gap:-gap]
            d = float(gap * pitch)
            kink = np.sqrt(square(left - right)) / d
            stretch = np.sqrt(np.maximum(square(left), square(right))) / d
            cost = kink + np.maximum(stretch - 1.25, 0)
            # Do not estimate a tangent across missing samples.
            for i in range(2 * gap + 1):
                cost[~ok[:, i : i + cost.shape[1]]] = 0
            dst = target[:, gap:-gap]
            np.maximum(dst, cost, out=dst)
    return score


def priority(xyz, pitch):
    score = bending(xyz, pitch)
    return np.where(xyz[..., 2] > 0, score + uniform_filter(score, 3) * 0.65, 0)


def select(values, valid, n):
    """Stable top-k with the same annotation budget even in a tie."""
    idx = np.flatnonzero(valid)
    out = np.zeros(valid.shape, bool)
    if n < 0 or n > len(idx):
        raise ValueError("Bad warning count")
    if n:
        v = values.ravel()[idx]
        threshold = np.partition(v, len(v) - n)[len(v) - n]
        above = idx[v > threshold]
        out.flat[above] = True
        out.flat[idx[v == threshold][: n - len(above)]] = True
    return out


def observations(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["in_this_version"] == "yes":
                yield (
                    int(r["turn"][1:]),
                    [float(r[c]) for c in "xyz"],
                    r["marked"] == "yes",
                )


def evaluate(root, scroll, labels):
    """Project each reported defect onto its nearest node on the indicated turn."""
    pitch = SCROLLS[scroll][2]
    rows = list(observations(labels))
    for turn in sorted({i for i, _, _ in rows}):
        name = f"{scroll}_t{turn:03}"
        q = reference(root, name)
        ok = np.all(q > 0, axis=2)
        q[~ok] = -1
        m = tifffile.imread(root / name / "mark.tif")
        base = (m > 1) & ok
        risk = priority(q, pitch)
        alert = select(risk, ok, int(base.sum()))
        base3 = maximum_filter(base, 3)
        alert3 = maximum_filter(alert, 3)
        for i, pt, published in rows:
            if i != turn:
                continue
            d2 = square(q - np.asarray(pt, "f4"))
            d2[~ok] = np.inf
            y, x = np.unravel_index(d2.argmin(), ok.shape)
            yield {
                "scroll": scroll,
                "turn": i,
                "published": int(published),
                "sites": int(ok.sum()),
                "budget": int(base.sum()),
                "distance": round(float(np.sqrt(d2[y, x]) / pitch), 4),
                "mark": int(base[y, x]),
                "alert": int(alert[y, x]),
                "near_mark": int(base3[y, x]),
                "near_alert": int(alert3[y, x]),
                "near_mark_sites": int((base3 & ok).sum()),
                "near_alert_sites": int((alert3 & ok).sum()),
            }
