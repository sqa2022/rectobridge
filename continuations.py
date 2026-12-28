"""Rank repeated observations of a torn edge with opaque candidate IDs."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist, fsum, isfinite, log
from pathlib import Path


@dataclass(frozen=True)
class Site:
    group: tuple
    point: tuple
    scores: dict
    winner: str | None
    lead: float
    anchor: bool


def best(scores):
    if len(scores) < 2:
        return None, 0
    a, b = sorted(scores, key=scores.get, reverse=True)[:2]
    gap = scores[a] - scores[b]
    return (a, gap) if gap > 1e-9 else (None, 0)


def observe(row):
    """Use fibre contrast and landing error at a single measurement."""
    values = {}
    strengths = {}
    for key, signal, miss in zip(
        row["names"], row["strength"], row["from_extension_um"], strict=True
    ):
        if not isinstance(key, str) or not key or key in values:
            raise ValueError("Expected distinct nonempty target IDs")
        if not isfinite(signal) or not isfinite(miss) or miss < 0:
            raise ValueError("Invalid candidate measurement")
        values[key] = max(signal, 0) - 3 * log(max(miss, 20) / 180)
        strengths[key] = signal
    top, lead = best(values)
    strong = top is not None and strengths[top] >= 4.5 and values[top] >= 0
    point = (row["centre"], row["edge"])
    if not all(map(isfinite, point)):
        raise ValueError("Expected two finite grid coordinates")
    # Source IDs only group observations. They never enter the target lookup.
    group = (row.get("scroll"), row["source"], row["side"])
    if not all(isinstance(s, str) and s for s in group[1:]) or not isinstance(
        group[0], (str, type(None))
    ):
        raise ValueError("Expected a scroll, source and side label")
    return Site(group, point, values, top, lead, strong)


def decide(site, others, *, spacing=128, radius=None, past=False):
    """One pass only. A pooled decision cannot vote at another location."""
    if (
        not isfinite(spacing)
        or spacing < 0
        or (radius is not None and (not isfinite(radius) or radius <= spacing))
    ):
        raise ValueError("Invalid separation bounds")
    votes, anchors, sides = defaultdict(list), Counter(), defaultdict(set)
    for peer in others:
        if peer.group != site.group or peer.winner not in site.scores:
            continue
        if past and peer.point >= site.point:
            continue
        distance = dist(peer.point, site.point)
        if distance <= spacing or (radius is not None and distance > radius):
            continue
        votes[peer.winner].append(min(peer.lead, 3))
        if peer.anchor:
            anchors[peer.winner] += 1
            sides[peer.winner].add(peer.point < site.point)
    bonus = {key: min(fsum(weights), 6) for key, weights in votes.items()}
    scores = {key: value + bonus.get(key, 0) for key, value in site.scores.items()}
    top, lead = best(scores)
    result = {
        "local": site.winner,
        "review": top,
        "match": None,
        "guarded": None,
        "anchors": anchors[top],
        "bonus": bonus.get(top, 0),
    }
    if top is None:
        return result
    local = site.winner == top and site.anchor
    # A distant, convincing result on the same edge can corroborate a
    # weaker landing. A marginal landing needs two such measurements.
    confirmed = anchors[top] >= 1 and site.scores[top] >= 2
    repeated = anchors[top] >= 2 and site.scores[top] >= 0
    if local or (lead >= 3 and (confirmed or repeated)):
        result["match"] = top
        # Do not propagate a weak landing across a possible sheet switch.
        if local or (len(sides[top]) == 2 and top == site.winner and site.lead >= 1):
            result["guarded"] = top
    return result


def group_sites(sites):
    groups = defaultdict(dict)
    for s in sites:
        group = groups[s.group]
        if s.point in group:
            raise ValueError("Duplicate location on this edge")
        group[s.point] = s
    return groups


def choose(rows, **options):
    sites = list(map(observe, rows))
    groups = group_sites(sites)
    return [decide(s, groups[s.group].values(), **options) for s in sites]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--spacing", type=float, default=128)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--past", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.observations.read_bytes())["trials"]
    print(
        json.dumps(
            choose(rows, spacing=args.spacing, radius=args.radius, past=args.past),
            indent=2,
        )
    )
