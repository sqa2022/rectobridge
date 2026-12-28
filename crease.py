"""Triage a FiberJoin pieces report without changing any geometry."""

import argparse
import json
from math import isfinite
from pathlib import Path


def disposition(decision, distance_um=None, strength=None):
    """Keep direct links and split provisional links by their supporting evidence."""
    if distance_um is not None and (not isfinite(distance_um) or distance_um < 0):
        raise ValueError("Expected a nonnegative trace distance")
    if strength is not None and not isfinite(strength):
        raise ValueError("Expected a finite median strength")
    if decision == "join":
        return "keep"
    if decision != "likely":
        return "skip"
    close = distance_um is not None and distance_um <= 30
    strong = strength is not None and strength >= 2
    return "keep" if close or strong else "review"


def triage(pairs):
    selected = {"keep": [], "review": [], "skip": []}
    for row in pairs:
        action = disposition(
            row["decision"],
            row.get("off_the_trace_from_before_um"),
            row.get("median_strength"),
        )
        selected[action].append(row["pieces"])
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="JSON saved with fiberjoin pieces --report"
    )
    report = json.loads(parser.parse_args().report.read_bytes())
    print(json.dumps(triage(report["pairs"]), indent=2))
