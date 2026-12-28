"""Review every scored match and deletion control against the complete panel list."""

import argparse
import json
from pathlib import Path

from continuation_score import panels
from mates import table
from tear_score import check


def supplement(rows):
    """Convert the early real-tear file. Truth is recorded by distance only."""
    for r in rows:
        if "skipped" in r:
            continue
        names = sorted(r["strength"])
        yield {
            "strength": [r["strength"][s] for s in names],
            "from_extension_um": [r["from_extension_um"][s] for s in names],
            "right": [r["from_truth_um"][s] < 47 for s in names],
        }


def compare(group, name, trials):
    recorded = all("both_right" in r for r in trials)
    counts = {"group": group, "panel": Path(name).stem, "cases": len(trials)}
    for column, field in (
        ("first", "both_right"),
        ("called", "both_sure"),
        ("absent", "both_false_alarm"),
    ):
        counts["fiberjoin_" + column] = (
            sum(r[field] for r in trials) if recorded else ""
        )
    counts["fiberjoin_correct"] = (
        sum(r["both_right"] and r["both_sure"] for r in trials) if recorded else ""
    )
    for label, settings in (
        ("fixed", {}),
        ("adaptive", {"adaptive": True}),
        ("selective", {"selective": True}),
    ):
        res = check(trials, **settings)
        for key in ("first", "called", "right", "absent_called"):
            counts[label + "_" + key] = res[key]
        if label == "selective":
            for key in ("gained", "lost"):
                counts[key] = res[key] if recorded else ""
    return counts


def evaluate(root):
    for group, name in panels():
        yield compare(group, name, json.loads((root / name).read_bytes())["trials"])
    for scroll in ("0139", "0172"):
        for gap in (2, 5):
            name = f"fit_PHerc{scroll}_{gap}mm.json"
            yield compare(
                "additional", name, json.loads((root / name).read_bytes())["trials"]
            )
    name = "real_tears.json"
    yield compare(
        "early", name, list(supplement(json.loads((root / name).read_bytes())))
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Path to FiberJoin results")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    table(args.out, list(evaluate(args.root)))
