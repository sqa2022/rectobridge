"""Compare original and fitted pages, keeping the queries paired."""

import argparse
import itertools
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from leaf_bind import dense, lattice, seeds
from leaf_rays import transfer
from leaf_scores import correlation, downsample, reference
from leaves import CHARTS, SCAN, Window
from radial import sheets
from radial_agreement import voluta
from radial_audit import write


def samples(data):
    support = dense((data > 0).astype("f")) > 0.999
    return np.where(support, dense(data), np.nan)


def counts(raw, fit, target):
    active = np.isfinite(target)
    old = active & np.isfinite(raw)
    gain = active & ~old
    a = abs(raw - target)
    b = abs(fit - target)
    return {
        "rays": active.sum(),
        "seeded": old.sum(),
        "raw3": (a <= 3).sum(),
        "fit3": (b <= 3).sum(),
        "new3": ((b <= 3) & gain).sum(),
        "raw6": (a <= 6).sum(),
        "fit6": (b <= 6).sum(),
        "new6": ((b <= 6) & gain).sum(),
    }


def geometry(turns, radii, window, grid):
    y, x = lattice(window, grid)
    baseline = samples(seeds(SCAN, window, CHARTS.values()))
    for i, (tid, chart_id) in enumerate(CHARTS.items()):
        mesh = voluta(turns, tid, True)
        rr, _ = transfer(mesh, y, x, grid.cx, grid.cy)
        row = counts(baseline[i], radii[i], rr)
        yield dict(turn=tid, chart=chart_id, **row), baseline[i], rr


def order(radii):
    rows = []
    for i, (a, b) in enumerate(itertools.pairwise(radii)):
        gap = b - a
        ok = np.isfinite(gap)
        rows.append(
            {
                "inner": list(CHARTS)[i],
                "outer": list(CHARTS)[i + 1],
                "both": ok.sum(),
                "crossing": (gap <= 0).sum(),
                "minimum": np.nanmin(gap),
            }
        )
    return rows


def image(path, j):
    with np.load(path / f"chart-{j:04}.npz") as page:
        return downsample(page["ink"], page["ok"])


def paired(raw, fit, refs, tid):
    a, ma = raw
    b, mb = fit
    target = refs[tid][0]
    common = ma & mb & np.isfinite(target)
    full = mb & np.isfinite(target)
    # Also hold the pixel set fixed when comparing to the seven wrong turns.
    strict = common & np.isfinite(np.stack([v[0] for v in refs.values()])).all(0)

    def best(v):
        scores = {k: correlation(v, im, strict) for k, (im, _) in refs.items()}
        return (
            max(scores, key=scores.get),
            scores[tid],
            max(x for k, x in scores.items() if k != tid),
        )

    return dict(
        paired=common.sum(),
        raw=correlation(a, target, common),
        fit=correlation(b, target, common),
        overlap=full.sum(),
        expanded=correlation(b, target, full),
        strict=strict.sum(),
        **{
            f"{method}_{field}": value
            for method, v in (("raw", a), ("fit", b))
            for field, value in zip(("best", "r", "next"), best(v), strict=True)
        },
    )


def evaluate(turns, ink, raw, fit, radii, out):
    window = Window()
    grid = next(sheets(SCAN))[0]
    refs = {j: reference(turns, ink, j, window, grid) for j in CHARTS}
    shape = (len(CHARTS), window.rows * 3 + 1, window.columns * 3 + 1)
    if radii.shape != shape or not np.isfinite(radii).all():
        raise ValueError("Incorrect fitted radii")
    out.mkdir(exist_ok=True, parents=True)
    geo = []
    scores = []
    tests = []
    before = []
    with ZipFile(out / "leaf-rays.zip", "x") as z:
        for i, (row, baseline, rr) in enumerate(geometry(turns, radii, window, grid)):
            tid, j = row["turn"], row["chart"]
            before.append(baseline)
            geo.append(row)
            a, b = image(raw, j), image(fit, j)
            result = paired(a, b, refs, tid)
            scores.append(dict(turn=tid, chart=j, **result))
            for name, (v, m) in (("raw", a), ("fit", b)):
                for other, (ref, _) in refs.items():
                    ok = m & np.isfinite(ref)
                    tests.append(
                        {
                            "chart": j,
                            "turn": tid,
                            "method": name,
                            "tested": other,
                            "pixels": ok.sum(),
                            "r": correlation(v, ref, ok),
                        }
                    )
            with z.open(f"layer-{tid}.npz", "w") as f:
                np.savez_compressed(
                    f,
                    seed=baseline,
                    fit=radii[i],
                    reference=rr,
                    seed_ink=a[0],
                    fit_ink=b[0],
                    seed_valid=a[1],
                    fit_valid=b[1],
                    studio=refs[tid][0],
                )
            print(
                tid,
                *(
                    round(float(result[k]), 3)
                    for k in ("raw", "fit", "expanded", "fit_best", "fit_next")
                ),
                flush=True,
            )
    write(out / "leaf-geometry.csv", geo)
    write(
        out / "leaf-order.csv",
        [
            dict(method=name, **r)
            for name, data in [("raw", before), ("fit", radii)]
            for r in order(data)
        ],
    )
    write(out / "leaf-scores.csv", scores)
    write(out / "leaf-matrix.csv", tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["turns", "ink", "original", "revised", "radii", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    evaluate(
        args.turns, args.ink, args.original, args.revised, np.load(args.radii), args.out
    )
