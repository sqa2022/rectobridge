"""Replay the four Winding Join folds and compare the same grid locations."""

import argparse
import csv
from pathlib import Path

import numpy as np

from flank_local import predict as local
from flank_probe import predict
from flanks import predict_intervals
from mates import table


def residuals(a, pitch, valid, model):
    q = predict_intervals(a, pitch, valid, predictor=model)
    if not np.array_equal(np.isfinite(q).all(1), valid):
        raise ValueError("Changed scoring locations")
    return np.linalg.norm(q[valid] - a[valid, 2:4], axis=1) * pitch


def scores(folder):
    from windingjoin.geometry import blocked, revised

    with Path(__file__).with_name("results").joinpath("join-intervals.csv").open() as f:
        pairs = list(csv.DictReader(f))
    for code in ("0211", "0139", "1447"):
        with np.load(folder / f"{code}.npz") as archive:
            mm = float(archive["mm"])
            for item in pairs:
                if item["scroll"] != code or item["eligible"] != "1":
                    continue
                a = archive[item["pair"]]
                before, _ = revised(a, mm, blocked(a, mm), "near")
                valid = np.isfinite(before)
                old = residuals(a, mm, valid, local)
                if (
                    valid.sum() != int(item["evaluated"])
                    or abs(np.median(old) - float(item["local_50"])) > 1e-6
                    or (old > 3).sum() != int(item["local_over3"])
                ):
                    raise ValueError("Original results differ")
                new = residuals(a, mm, valid, predict)
                out = {
                    k: item[k]
                    for k in (
                        "scroll",
                        "pair",
                        "evaluated",
                        "development",
                        "upstream_dev",
                        "quadratic_50",
                        "quadratic_over3",
                        "local_50",
                        "local_90",
                        "local_99",
                        "local_over3",
                    )
                }
                for q in [50, 90, 99]:
                    out[f"probe_{q}"] = round(float(np.percentile(new, q)), 8)
                out["probe_over3"] = int((new > 3).sum())
                out["recovered"] = int(((old > 3) & (new <= 3)).sum())
                out["lost"] = int(((old <= 3) & (new > 3)).sum())
                yield out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    table(args.output, list(scores(args.folder)))
