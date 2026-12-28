"""Cross-scan calibration, paired controls and per-seam CT summaries."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from join_angle import ACROSS, AFTER, BEFORE, CLOSEST, SHIFTS, N
from join_sites import LEVEL

GRID = np.arange(0, 90.5, 0.5)


def seam_ids(sites):
    return np.char.add(np.char.add(sites["left"], "/"), sites["right"])


def weighted_curve(scores, labels):
    """Average the within-seam warning fractions. Ties at the cutoff warn."""
    _, ids, count = np.unique(labels, return_inverse=True, return_counts=True)
    w = 1 / count[ids]
    order = np.argsort(scores)
    total = np.r_[0, np.cumsum(w[order])]
    return 1 - total[np.searchsorted(scores[order], GRID)] / total[-1]


def calibration(sites, angles):
    selected = (sites["kind"] == "join") & np.isfinite(angles[:, [BEFORE, 5, 6]]).all(1)
    if not selected.any():
        raise ValueError("No complete incoming control triples")
    ids = seam_ids(sites)[selected]
    normal, neg, pos = (
        weighted_curve(angles[selected, j], ids) for j in (BEFORE, 5, 6)
    )
    return ((1 - normal) + (neg + pos) / 2) / 2


def cutoffs(runs):
    curves = {sc: calibration(s, a) for sc, (s, a) in runs.items()}
    if len(curves) < 2:
        raise ValueError("Calibration needs independent scans")
    out = {}
    for sc in curves:
        train = np.mean([v for key, v in curves.items() if key != sc], axis=0)
        out[sc] = float(GRID[np.flatnonzero(train >= train.max() - 1e-12)[-1]])
    return out


def med(x):
    v = x[np.isfinite(x)]
    return round(float(np.median(v)), 5) if len(v) else None


def auc(ordinary, other):
    n, m = len(ordinary), len(other)
    if not n or not m:
        return None
    r = rankdata(np.r_[ordinary, other])
    return round(float((r[n:].sum() - m * (m + 1) / 2) / (n * m)), 5)


def paired(theta, changed, cut):
    j = theta[:, ACROSS]
    same = np.isfinite(theta[:, [BEFORE, ACROSS, AFTER]]).all(1)
    different = changed & np.isfinite(theta[:, [ACROSS, CLOSEST]]).all(1)
    flank = (theta[:, BEFORE] + theta[:, AFTER]) / 2
    diff = j[different] - theta[different, CLOSEST]
    return {
        "bridges": len(theta),
        "measured": np.isfinite(j).sum(),
        "flag": (j >= cut).sum(),
        "paired": same.sum(),
        "incoming_deg": med(theta[same, BEFORE]),
        "bridge_deg": med(j[same]),
        "outgoing_deg": med(theta[same, AFTER]),
        "excess_deg": med((j - flank)[same]),
        "different": changed.sum(),
        "both": different.sum(),
        "join_minus_nearest_deg": med(diff),
        "join_lower": (diff < 0).sum(),
        "join_higher": (diff > 0).sum(),
    }


def summaries(scan, sites, theta, cut):
    join = sites["kind"] == "join"
    ids = seam_ids(sites)
    changed = (sites["address"][:, 2:] != sites["closest"]).any(1)
    seams = []
    for name in np.unique(ids[join]):
        take = (ids == name) & join
        left, right = name.split("/")
        row = paired(theta[take], changed[take], cut)
        seams.append({"scan": scan, "left": left, "right": right, **row})
    total = paired(theta[join], changed[join], cut)
    total.update(
        {
            "scan": scan,
            "seams": len(seams),
            "cut_deg": cut,
            "with_flags": sum(row["flag"] > 0 for row in seams),
        }
    )
    for col in [
        "incoming_deg",
        "bridge_deg",
        "outgoing_deg",
        "excess_deg",
        "join_minus_nearest_deg",
    ]:
        values = np.array([s[col] for s in seams if s[col] is not None])
        total["seam_" + col] = med(values)
    return seams, total


def controls(scan, sites, theta, cut):
    groups = []
    for key in ("adjacent", "other"):
        x = theta[sites["kind"] == key, ACROSS]
        groups.append(x[np.isfinite(x)])
    area = auc(*groups)
    for name, g in zip(("adjacent", "other"), groups, strict=True):
        yield {
            "scan": scan,
            "order": name,
            "pairs": (sites["kind"] == name).sum(),
            "measured": len(g),
            "median_deg": med(g),
            "cut_deg": cut,
            "flag": (g >= cut).sum(),
            "order_auc": area,
        }


def response(scan, sites, theta, cut):
    labels = seam_ids(sites)
    for name, start, offset in (
        ("incoming", BEFORE, SHIFTS),
        ("bridge", ACROSS, SHIFTS),
        ("outgoing", AFTER, [0]),
    ):
        cols = slice(start, start + len(offset))
        good = (sites["kind"] == "join") & np.isfinite(theta[:, cols]).all(1)
        y = theta[good, cols]
        _, ids, sizes = np.unique(labels[good], return_inverse=True, return_counts=True)
        for j, d in enumerate(offset):
            flag = y[:, j] >= cut
            frac = np.average(flag, weights=1 / sizes[ids])
            yield {
                "scan": scan,
                "path": name,
                "shift_um": d,
                "complete": len(y),
                "seams": len(sizes),
                "flag": int(flag.sum()),
                "mean_seam_rate": round(float(frac), 6),
                "median_deg": med(y[:, j]),
            }


def landmarks(scan, file):
    with file.open(newline="") as stream:
        labels = list(csv.DictReader(stream))
    for kind in ("jump", "fold cut short"):
        x = np.array(
            [
                [float(r["landmark"]), float(r["offset"])]
                for r in labels
                if r["kind"] == kind
            ]
        )
        ok = np.isfinite(x).all(1)
        a, b = x[ok].T
        yield {
            "scan": scan,
            "label": kind,
            "listed": len(x),
            "measured": np.isfinite(x[:, 0]).sum(),
            "paired": ok.sum(),
            "higher": (a > b).sum(),
            "ties": (a == b).sum(),
            "location_deg": med(a),
            "comparison_deg": med(b),
            "delta_deg": med(a - b),
        }


def load_runs(root):
    runs = {}
    for scan in LEVEL:
        with np.load(root / (scan + ".npz")) as f:
            s = dict(f)
        a = np.load(root / (scan + "-scores.npy"))
        if str(s["scan"]) != scan or a.shape != (len(s["kind"]), 2 * N + 2):
            raise ValueError(f"Check site and score files for {scan}")
        runs[scan] = (s, a)
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sections", type=Path)
    a = p.parse_args()
    runs = load_runs(a.root)
    cuts = cutoffs(runs)
    rows = {"seams": [], "scans": [], "order": [], "shifts": [], "landmarks": []}
    for sc, (s, t) in runs.items():
        seams, total = summaries(sc, s, t, cuts[sc])
        rows["seams"].extend(seams)
        rows["scans"].append(total)
        rows["order"].extend(controls(sc, s, t, cuts[sc]))
        rows["shifts"].extend(response(sc, s, t, cuts[sc]))
        if a.sections:
            with (a.sections / f"{sc}-rows.csv").open(newline="") as f:
                lengths = {int(row["index"]): row for row in csv.DictReader(f)}
            for i in np.flatnonzero(s["view"]):
                rows.setdefault("rows", []).append(
                    {
                        "scan": sc,
                        "left": s["left"][i],
                        "right": s["right"][i],
                        "larger_field": int(s["view"][i] == 2),
                        **lengths[i],
                    }
                )
        path = a.root / (sc + "-marks.csv")
        if path.exists():
            rows["landmarks"].extend(landmarks(sc, path))
    a.out.mkdir(parents=True, exist_ok=True)
    for key, values in rows.items():
        if values:
            with (a.out / f"join-ct-{key}.csv").open("x", newline="") as f:
                dst = csv.DictWriter(f, values[0].keys(), lineterminator="\n")
                dst.writeheader()
                dst.writerows(values)


if __name__ == "__main__":
    main()
