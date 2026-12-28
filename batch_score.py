"""Replay each FiberJoin panel separately, with unrelated source and target labels."""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from math import dist
from pathlib import Path

from continuation_score import panels
from continuations import choose, decide, group_sites, observe
from mates import table
from selective_score import supplement

REPEATS = 20


def prepare(trials, seed, *, remove=False):
    """Keep the scoring labels separate, even where the two original IDs match."""
    rng = random.Random(seed)
    sources, targets = {}, {}
    rows = []
    answers = []
    for r in trials:
        scope = r.get("scroll")
        src = sources.setdefault((scope, r["source"]), f"s{rng.getrandbits(96):024x}")
        options = list(
            zip(
                r["names"],
                r["strength"],
                r["from_extension_um"],
                r["right"],
                strict=True,
            )
        )
        rng.shuffle(options)
        row = {
            "source": src,
            "side": r["side"],
            "centre": r["centre"],
            "edge": r["edge"],
            "names": [],
            "strength": [],
            "from_extension_um": [],
        }
        valid = set()
        for name, signal, miss, right in options:
            key = targets.setdefault((scope, name), f"t{rng.getrandbits(96):024x}")
            if remove and right:
                continue
            row["names"].append(key)
            row["strength"].append(signal)
            row["from_extension_um"].append(miss)
            if right:
                valid.add(key)
        answers.append(valid)
        rows.append(row)
    return rows, answers, {v: k for k, v in targets.items()}


def decoded(trials, seed):
    rows, _, names = prepare(trials, seed)
    return [
        tuple(names.get(t[key]) for key in ("local", "review", "match", "guarded"))
        for t in choose(rows)
    ]


def random_winners(sites, rng):
    """Permute which identity has the strongest evidence, keeping each margin."""
    return [
        replace(s, winner=rng.choice(tuple(s.scores))) if s.winner else s for s in sites
    ]


def evaluate(label, path, trials):
    if decoded(trials, 77) != decoded(trials[::-1], 111)[::-1]:
        raise ValueError("Identity or order dependence in " + path)
    rows, answers, _ = prepare(trials, 123)
    stripped, _, _ = prepare(trials, 123, remove=True)
    sites, removed = list(map(observe, rows)), list(map(observe, stripped))
    groups, absent = group_sites(sites), group_sites(removed)
    result = Counter()
    controls = [
        group_sites(random_winners(sites, random.Random(seed)))
        for seed in range(REPEATS)
    ]
    for s, m, valid in zip(sites, removed, answers, strict=True):
        peers = groups[s.group].values()
        vote = decide(s, peers)
        close = [p for p in peers if dist(p.point, s.point) > 128]
        similar = [p for p in close if p.scores.keys() == s.scores.keys()]
        eligible = any(p.winner in s.scores for p in close)
        local = s.winner in valid
        pooled = vote["review"] in valid
        result.update(
            other_site=eligible,
            local_first=local,
            batch_first=pooled,
            gained=pooled and not local,
            lost=local and not pooled,
            called=vote["match"] is not None,
            correct=vote["match"] in valid,
            guarded=vote["guarded"] is not None,
            guarded_correct=vote["guarded"] in valid,
            drop_one=decide(m, peers)["match"] is not None,
            drop_all=decide(m, absent[m.group].values())["match"] is not None,
            identical_site=bool(similar),
            identical_first=decide(s, similar)["review"] in valid,
            earlier_first=decide(s, peers, past=True)["review"] in valid,
            nearby_first=decide(s, peers, radius=2048)["review"] in valid,
            far_first=decide(s, peers, spacing=512)["review"] in valid,
            shuffled_first_sum=sum(
                decide(s, group[s.group].values())["review"] in valid
                for group in controls
            ),
        )
    upstream = all("both_right" in r for r in trials)
    return dict(
        group=label,
        panel=Path(path).stem,
        cases=len(trials),
        edges=len(groups),
        fiberjoin_first=sum(r["both_right"] for r in trials) if upstream else "",
        **result,
    )


def datasets(root):
    for group, name in panels():
        yield group, name, json.loads((root / name).read_bytes())["trials"]
    for scroll in ("0139", "0172"):
        for gap in (2, 5):
            name = f"fit_PHerc{scroll}_{gap}mm.json"
            yield "fit", name, json.loads((root / name).read_bytes())["trials"]
    early = []
    for t in json.loads((root / "real_tears.json").read_bytes()):
        if "skipped" in t:
            continue
        r = next(supplement([t]))
        r.update({k: t[k] for k in ("source", "scroll", "side", "edge", "centre")})
        r["names"] = sorted(t["strength"])
        early.append(r)
    yield "early", "real_tears.json", early


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table(args.output, [evaluate(*d) for d in datasets(args.results)])
