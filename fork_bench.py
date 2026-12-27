"""Replay the CT choices. No reference answers are needed at this step."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fork import choose
from fork_plane import section
from fork_scans import ROOT, sample, scan_index

RESULTS = ROOT / "results"
SERIES = ("predictions", "aligned", "hundred")


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def measure(index, row):
    xyz = [[float(row[k + d]) for d in "xyz"] for k in "pab"]
    plane = section(xyz, axial=row["series"] == "predictions")
    v = sample(index, row["scroll"], plane)
    return plane, v, choose(v, plane.marks)


def check(index, out, collect=None):
    points = read_rows(RESULTS / "fork_marks.csv")
    for name in SERIES:
        records = read_rows(RESULTS / f"fork_{name}.csv")
        cases = [r for r in points if r["series"] == name]
        max_err = 0
        with (out / f"fork_{name}.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(records[0])
            for r, expected in zip(cases, records, strict=True):
                if any(r[k] != expected[k] for k in ("scroll", "place")):
                    raise ValueError("The two case lists disagree")
                plane, v, d = measure(index, r)
                raw = np.array([d.score, d.confidence, *d.votes])
                ref = np.array([float(expected[k]) for k in list(expected)[2:]])
                max_err = max(max_err, float(abs(raw - ref).max()))
                if not np.allclose(raw, ref, atol=2e-4, rtol=0) or (d.score > 0) != (
                    ref[0] > 0
                ):
                    raise ValueError(
                        f"Prediction changed on {name} {r['place']}: {raw} vs {ref}"
                    )
                writer.writerow([r["scroll"], r["place"], *[f"{a:.8f}" for a in raw]])
                if collect is not None:
                    collect(r, plane, v, d)
        print(f"{name}: {len(cases)} checked, max difference {max_err:.7g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing CT ranges (334.3 MiB total)"
    )
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    index = scan_index(args.cache, args.fetch)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.viewer:
        from fork_view import Review

        review = Review()
        check(index, args.out, review.add)
        review.save(args.out / "fork.html")
    else:
        check(index, args.out)


if __name__ == "__main__":
    main()
