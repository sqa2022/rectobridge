"""Compare the same candidate lists and review the released cuts of FiberJoin."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from crease import disposition
from mates import table
from tear_score import FILES, check


def panels():
    for name in FILES:
        yield "tear", "0.3.0/" + name
    for scroll in ("0139", "0172", "1667"):
        for gap in (2, 5):
            yield "gap", f"fresh_PHerc{scroll}_{gap}mm.json"
    for turns in ("w028-w045", "w046-w058"):
        yield "paris", f"PHercParis4/hidden_gaps_{turns}.json"


def compare(folder):
    for case, name in panels():
        trials = json.loads((folder / name).read_bytes())["trials"]
        old = check(trials)
        new = check(trials, adaptive=True)
        yield {
            "group": case,
            "panel": Path(name).stem,
            "fiberjoin_confirmed_right": sum(
                t["both_right"] and t["both_sure"] for t in trials
            ),
            "fiberjoin_absent_called": sum(t["both_false_alarm"] for t in trials),
            "fixed_first": old["first"],
            "fixed_called": old["called"],
            "fixed_right": old["right"],
            "fixed_absent_called": old["absent_called"],
            **new,
        }


def cuts(rows):
    """Apply the release's 47 µm inclusion rule after scoring each decision."""
    groups = defaultdict(Counter)
    for entry in rows:
        if entry["version"] != "new":
            continue
        row = entry["row"]
        answer = entry["answer"]
        if row.get("decision", answer) != answer:
            raise ValueError("Inconsistent cut decision")
        action = disposition(
            answer,
            row.get("off_the_trace_from_before_um"),
            row.get("median_strength"),
        )
        if entry["kind"] == "right":
            key = "right"
        elif entry["kind"] == "wrong":
            key = "hidden" if entry["hidden"] else "listed"
            if entry["sep"] < 47:
                key = "closer"
        else:
            raise ValueError("Unknown cut type")
        counts = groups[entry["set"], entry["scroll"], key]
        counts["total"] += 1
        counts["original"] += int(answer in ("join", "likely"))
        counts[action] += 1
    for (kind, scroll, key), c in sorted(groups.items()):
        yield {
            "set": kind,
            "scroll": scroll,
            "condition": key,
            "total": c["total"],
            "original": c["original"],
            "keep": c["keep"],
            "review": c["review"],
            "skip": c["skip"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="FiberJoin results directory")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    choices = list(compare(args.folder))
    with gzip.open(args.folder / "0.7.0/answers.jsonl.gz") as f:
        review = list(cuts(json.loads(line) for line in f))
    args.out.mkdir(exist_ok=True, parents=True)
    table(args.out / "continuations.csv", choices)
    table(args.out / "cut-review.csv", review)
