"""Compare the same traced fibres before and after linking winding grids."""

import argparse
import csv
import json
import sys
from pathlib import Path

from passage_score import score


def report(method, root, ref, traces):
    record = json.loads((root / "strip.json").read_bytes())
    links = record["links"]
    maps = record["maps"]
    expected = 1 if method == "sheetwalk" else -1
    numbers = {int(n[1:]) for n in maps}
    adjacent = sum(i + 1 in numbers for i in numbers)
    off = sum(int(r["right"][1:]) - int(r["left"][1:]) != expected for r in links)
    inputs = {
        "maps": len(maps),
        "adjacent": adjacent,
        "selected": len(links),
        "off_order": off,
    }
    for name in ("native_largest", "joined_largest", "unique"):
        inputs[name + "_cm2"] = round(record[name + "_mm2"] / 100, 3)
    for radius in (0.042, 0.084):
        trial = list(score(traces, root, radius))
        baseline = list(score(traces, ref, radius))
        for a, b in zip(trial, baseline, strict=True):
            if any(a[k] != b[k] for k in a if not k.startswith("joined")):
                raise ValueError("Mismatched traces or input maps")
        length = sum(r["length_mm"] for r in trial)
        row = dict(
            inputs,
            radius_um=round(1000 * radius),
            fibres=len(trial),
            total_mm=round(length, 3),
        )
        row["samples"] = sum(r["samples"] for r in trial)
        row["outside"] = sum(r["outside"] for r in trial)
        for name, values, field in (
            ("native", trial, "native"),
            ("joined", trial, "joined"),
            ("ordered", baseline, "joined"),
        ):
            row[name + "_mm"] = round(sum(r[field + "_mm"] for r in values), 3)
            breaks = sum(r[field + "_breaks"] for r in values)
            row[name + "_breaks"] = breaks
            row[name + "_per_m"] = round(1000 * breaks / length, 3)
        row["improved"] = sum(r["joined_mm"] > r["native_mm"] for r in trial)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan")
    p.add_argument("method", choices=("sheetwalk", "turnlinks"))
    for k in ("strip", "reference", "traces"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    rows = [
        dict(scan=args.scan, method=args.method, **d)
        for d in report(args.method, args.strip, args.reference, args.traces)
    ]
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
