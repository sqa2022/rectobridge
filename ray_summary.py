"""Compare the same strips, retaining a separate count for each region."""

import argparse
import csv
from pathlib import Path

from mates import table
from ray_check import LINKS

METRICS = ("at2", "at3", "at6", "single3")


def load(source):
    paths = [source] if source.is_file() else [source / (k + ".csv") for k in LINKS]
    rows = {}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                uid = row["id"]
                if uid in rows or uid.split("-")[0] not in LINKS:
                    raise ValueError("Repeated or unexpected strip")
                rows[uid] = row
    return rows


def summarize(name, rows, prefix=""):
    for scroll in LINKS:
        selected = [r for uid, r in rows.items() if uid.split("-")[0] == scroll]
        if not selected:
            raise ValueError(f"Missing {scroll}")
        counts = {m: 0 for m in METRICS}
        n = 0
        for r in selected:
            a, b, c, d = [int(r[prefix + k]) for k in METRICS]
            if not (0 <= a <= b <= c <= int(r["n"]) and 0 <= d <= b):
                raise ValueError(r["id"])
            n += int(r["n"])
            for k in METRICS:
                counts[k] += int(r[prefix + k])
        yield {
            "scroll": scroll,
            "method": name,
            "strips": len(selected),
            "n": n,
            **counts,
        }


def study(first, survey, two, three):
    target = None
    for name, path in [
        ("first-pass", first),
        ("survey", survey),
        ("two", two),
        ("three", three),
    ]:
        rows = load(path)
        current = {k: int(v["n"]) for k, v in rows.items()}
        if target is None:
            target = current
        if target != current:
            raise ValueError("Strip lists do not agree")
        if name in ("two", "three"):
            yield from summarize(name + "-before", rows, "before_")
        yield from summarize(name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "survey", "two", "three", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    table(args.output, list(study(args.first, args.survey, args.two, args.three)))
