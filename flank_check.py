"""Run the published Winding Join protocol, then measure the same hidden matches."""

import argparse
import csv
from pathlib import Path

import numpy as np

from flanks import predict_intervals
from mates import table


def audit(anchors, pitch, values, published):
    valid = np.isfinite(values)
    n = int(valid.sum())
    eligible = (
        n >= 250
        and round(n / max(1, len(anchors)), 6) >= 0.4
        and len(np.unique(anchors[:, 0])) >= 80
    )
    if (
        int(published["matches"]) != len(anchors)
        or int(published["evaluated"]) != n
        or (published["eligible"] == "True") != eligible
    ):
        raise ValueError("Published match counts differ")
    if n:
        for q in [50, 90, 99]:
            if (
                abs(
                    np.percentile(values[valid], q)
                    - float(published["affine_" + str(q)])
                )
                > 5.0e-5
            ):
                raise ValueError(f"Different baseline at percentile {q}")
    if not eligible:
        return None
    prediction = predict_intervals(anchors, pitch, valid)
    if not np.array_equal(valid, np.isfinite(prediction).all(1)):
        raise ValueError("Changed scoring mask")
    return np.linalg.norm(prediction[valid] - anchors[valid, 2:4], axis=1) * pitch


def scores(code, archive, checkout, *, local=False):
    from windingjoin.geometry import blocked, revised

    with (checkout / "results" / code / "placements.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (checkout / "examples" / "placement.csv").open() as f:
        curved = {r["pair"]: r for r in csv.DictReader(f) if r["scroll"] == code}
    eligible = 0
    with np.load(archive, allow_pickle=False) as z:
        if set(z.files) != {r["pair"] for r in rows} | {"mm"}:
            raise ValueError("Expected all adjacent pairs")
        pitch = float(z["mm"])
        for r in rows:
            key = r["pair"]
            a = z[key]
            before, _ = revised(a, pitch, blocked(a, pitch), "near")
            after = audit(a, pitch, before, r)
            ref = curved[key]
            if any(ref[k] != r[k] for k in ("matches", "evaluated", "eligible")):
                raise ValueError("Mismatched quadratic benchmark")
            row = {
                "scroll": code,
                "pair": key,
                "matches": len(a),
                "evaluated": int(r["evaluated"]),
                "eligible": int(after is not None),
                "development": 0,
                "upstream_dev": int(r["development"] == "True"),
            }
            for q in ("50", "90", "99"):
                # The two published versions agree on all medians. Tail
                # percentiles differ by up to 0.000068 mm between tables.
                tolerance = 0.0 if q == "50" else 0.0001
                if (
                    after is not None
                    and abs(float(ref["classic_" + q]) - float(r["affine_" + q]))
                    > tolerance
                ):
                    raise ValueError("Classic percentiles differ")
                row["quadratic_" + q] = ref["quadratic_" + q]
            row["quadratic_over3"] = ref["quadratic_over_3mm"]
            row["flank_over3"] = int((after > 3).sum()) if after is not None else ""
            if after is not None:
                row["development"] = int(code == "0211" and eligible % 4 == 0)
                eligible += 1
            methods = [
                ("affine", before[np.isfinite(before)]),
                ("flank", after),
            ]
            if local:
                refined = None
                if after is not None:
                    from flank_local import predict

                    valid = np.isfinite(before)
                    estimate = predict_intervals(a, pitch, valid, predictor=predict)
                    if not np.array_equal(np.isfinite(estimate).all(1), valid):
                        raise ValueError("Changed local scoring mask")
                    refined = (
                        np.linalg.norm(estimate[valid] - a[valid, 2:4], axis=1) * pitch
                    )
                methods.append(("local", refined))
                row["local_over3"] = (
                    int((refined > 3).sum()) if refined is not None else ""
                )
            for method, v in methods:
                q50, q90, q99 = (
                    np.percentile(v, [50, 90, 99])
                    if after is not None
                    else ("", "", "")
                )
                for label, val in zip(
                    ("50", "90", "99", "over1", "mean"),
                    (
                        q50,
                        q90,
                        q99,
                        np.mean(v > 1) if after is not None else "",
                        np.mean(v) if after is not None else "",
                    ),
                    strict=True,
                ):
                    row[method + "_" + label] = (
                        round(float(val), 8) if after is not None else ""
                    )
            yield row


def summary(rows, method="flank"):
    selected = [r for r in rows if r["eligible"]]
    print(len(selected), sum(r["evaluated"] for r in selected), flush=True)
    for k in ("50", "90", "99", "over1", "mean"):
        a, b = np.array(
            [[r[m + "_" + k] for m in ("affine", method)] for r in selected]
        ).T
        print(
            k,
            *np.round([np.median(a), np.median(b), np.mean(a), np.mean(b)], 5),
            int((b < a).sum()),
            int((b == a).sum()),
            int((b > a).sum()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=["0211", "0139", "1447"])
    for field in ("archive", "checkout", "out"):
        p.add_argument(field, type=Path)
    p.add_argument(
        "--local", action="store_true", help="Run the bounded local correction too"
    )
    args = p.parse_args()
    rows = list(scores(args.code, args.archive, args.checkout, local=args.local))
    table(args.out, rows)
    summary(rows, "local" if args.local else "flank")
