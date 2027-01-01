"""Rank the full surface catalogue where the standard shortlist is unavailable."""

import argparse
import json
from pathlib import Path

import numpy as np

from layer_order import order_vote
from layer_panels import panels, read_layers
from mates import table


def site(row):
    return tuple(row[k] for k in ("source", "side", "edge", "centre", "gap_mm"))


def shortlist(near, far):
    score, votes = order_vote(near, far)
    if len(score) < 2:
        return None, False
    first, second = np.argsort(-score)[:2]
    lead = score[first] - score[second]
    if lead <= 1e-9:
        return None, False
    support = votes[first] >= max(12, 0.25 * near.shape[1])
    return first, bool(lead > 0.2 and support)


def sections(layers, scale, trial, rng):
    # Use the same 24 mm width at every site. Move the two banks farther
    # from the gap and change the ray spacing for the second reading.
    src = layers[trial["source"]]
    for inset, step in ((0.4, 0.4), (0.6, 0.5)):
        frame = src.front(
            trial["side"],
            trial["edge"] * scale,
            trial["centre"] * scale,
            24,
            trial["gap_mm"],
            inset=inset,
            step=step,
        )
        near = np.sort(frame.bank(layers.values(), False), axis=0)
        order = rng.permutation(len(layers))
        far = frame.bank(layers.values(), True)[order]
        yield near, far, np.array(list(layers))[order]


def recommend(views):
    picks = []
    for near, far, names in views:
        i, supported = shortlist(near, far)
        picks.append((None if i is None else names[i], supported))
    (first, a), (second, b) = picks
    return first, a and b and first == second


def score(root, mesh):
    places = json.loads((root / "results/windcon/places.json").read_bytes())
    rng = np.random.default_rng(316)
    for scan, case, config, path in panels(root):
        if case != "tear" or scan.endswith("9B"):
            continue
        layers, scale = read_layers(mesh / scan, json.loads(config.read_bytes()))
        known = {site(t) for t in json.loads(path.read_bytes())["trials"]}
        held = [t for t in places if t["test"] == "tear_held" and t["scroll"] == scan]
        if not known <= {site(t) for t in held}:
            raise ValueError("Tear locations differ")
        for index, trial in enumerate(held):
            if site(trial) in known:
                continue
            views = list(sections(layers, scale, trial, rng))
            first, supported = recommend(views)
            right = set(trial["right_wraps"])
            if not right.intersection(layers):
                raise ValueError("Missing reference sheet")
            without = []
            for near, far, names in views:
                mask = np.array([name not in right for name in names])
                without.append((near, far[mask], names[mask]))
            _, alternative = recommend(without)
            yield {
                "scroll": scan,
                "index": index,
                "ranked": int(first is not None),
                "first": int(first in right),
                "supported": int(supported),
                "correct": int(supported and first in right),
                "alternative": int(alternative),
                "windcon": trial["windcon"],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "mesh", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    table(args.out, list(score(args.source, args.mesh)))
