"""Paired checks on the four released FiberJoin panels, including no-match controls."""

import argparse
import json
from pathlib import Path

from mates import table
from tear import rank

FILES = [
    "held_out_tears_PHerc0139.json",
    "held_out_tears_PHerc0172.json",
    "held_out_tears_PHerc1667.json",
    "new_scroll_tears_PHerc0009B.json",
]


def check(trials, *, adaptive=False, selective=False):
    recorded = all("both_right" in t and "both_sure" in t for t in trials)
    first = accepted = correct = missing = gains = losses = 0
    for r in trials:
        # Only two measurements per candidate go to the ranker.
        x, y = r["strength"], r["from_extension_um"]
        i, match = rank(x, y, adaptive=adaptive, selective=selective)
        a = r["right"]
        if len(x) != len(a) or not any(a):
            raise ValueError("Unscorable trial")
        hit = i is not None and a[i]
        first += int(hit)
        accepted += int(match is not None)
        correct += int(match is not None and a[match])
        if recorded:
            gains += int(hit and not r["both_right"])
            losses += int(not hit and r["both_right"])
        ids = [j for j, good in enumerate(a) if not good]
        _, guess = rank(
            [x[j] for j in ids],
            [y[j] for j in ids],
            adaptive=adaptive,
            selective=selective,
        )
        missing += int(guess is not None)
    return {
        "cases": len(trials),
        "fiberjoin_first": sum(r["both_right"] for r in trials) if recorded else None,
        "fiberjoin_match": sum(r["both_sure"] for r in trials) if recorded else None,
        "first": first,
        "gained": gains if recorded else None,
        "lost": losses if recorded else None,
        "called": accepted,
        "right": correct,
        "absent_called": missing,
    }


def study(folder):
    for f in FILES:
        trials = json.loads((folder / f).read_bytes())["trials"]
        yield {"scroll": Path(f).stem.split("_")[-1], **check(trials)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="FiberJoin results/0.3.0")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    table(args.out, list(study(args.folder)))
