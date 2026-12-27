"""Summarize existing comparison tables and check the published baseline rows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(rows, upstream):
    def key(r):
        return r["lower"], r["upper"], r["slot"], r["method"]

    wanted = {
        key(r): r
        for r in records(upstream)
        if r["scroll"] == "PHerc0139"
        and r["subset"] == "all"
        and r["method"] in ("even", "nearest", "estimate")
    }
    local = {key(r): r for r in rows}
    if len(wanted) != 63:
        raise ValueError("Expected 21 target layers and three baseline methods")
    for k, ref in wanted.items():
        row = local[k]
        if (
            any(row[x] != ref[x] for x in ("n", "over8"))
            or abs(float(row["mae"]) - float(ref["mae"])) > 1e-6
        ):
            raise ValueError(f"Published result differs for {k}")
    print("Verified all 63 baseline rows")


def report(root, upstream):
    table = records(root / "infill.csv")
    if upstream:
        check(table, upstream)
    for group in ("development", "extension", "public", "additional", "all"):
        trials = defaultdict(dict)
        for r in table:
            category = "additional" if r["group"] == "additional" else "public"
            if group in (r["group"], category, "all"):
                trials[r["method"]][r["lower"], r["upper"], r["slot"]] = r
        if not trials:
            continue
        for label, entries in trials.items():
            n = sum(int(r["n"]) for r in entries.values())
            mae = sum(float(r["mae"]) * int(r["n"]) for r in entries.values()) / n
            percentages = [
                100 * sum(int(r[k]) for r in entries.values()) / n
                for k in ("within2", "over8")
            ]
            print(group, label, n, round(mae, 4), *[round(d, 3) for d in percentages])
        wins = sum(
            int(r["over8"]) < int(trials["estimate"][k]["over8"])
            for k, r in trials["infill"].items()
        )
        print("Lower over-eight rate", wins, "of", len(trials["infill"]))
    known = [r for r in records(root / "infill-count.csv") if r["interior"] != ""]
    for cutoff in (0, 0.6):
        keep = [r for r in known if float(r["p" + r["guess"]]) >= cutoff]
        print(
            "Count cutoff",
            cutoff,
            "correct",
            sum(r["guess"] == r["interior"] for r in keep),
            "of",
            len(keep),
            "retained from",
            len(known),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    report(args.root, args.reference)
