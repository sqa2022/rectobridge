"""Break the correspondence between repeated targets on a known interval."""

import argparse
import random
from collections import Counter
from pathlib import Path

from batch_score import REPEATS, datasets, prepare
from continuations import choose, group_sites, observe
from mates import table


def changes(sites, seed, mode):
    """Cycle all target identities in part of each track. Never use answers."""
    rng = random.Random(seed)
    relabel = {}
    for group, points in group_sites(sites).items():
        keys = sorted({k for s in points.values() for k in s.scores})
        if len(keys) < 2 or len(points) < 2:
            continue
        rng.shuffle(keys)
        next_key = dict(zip(keys, keys[1:] + keys[:1], strict=True))
        n = len(points)
        if mode == "step":
            start, stop = n // 2, n
        elif mode == "slip":
            start = rng.randrange(n)
            stop = start + 1
        elif mode == "island":
            if n < 3:
                continue
            start = max(1, n // 3)
            stop = n - start
        else:
            raise ValueError("Expected step, island or slip")
        for point in sorted(points)[start:stop]:
            relabel[group, point] = next_key
    return relabel


def evaluate(trials, seed, mode):
    rows, answers, _ = prepare(trials, seed)
    sites = list(map(observe, rows))
    renaming = changes(sites, seed, mode)
    grade = []
    for row, valid, s in zip(rows, answers, sites, strict=True):
        keys = renaming.get((s.group, s.point), {})
        row["names"] = [keys.get(k, k) for k in row["names"]]
        grade.append({keys.get(k, k) for k in valid})
    score = Counter(cases=len(rows), relabeled=len(renaming))
    for d, valid, site, expected in zip(
        choose(rows), grade, sites, answers, strict=True
    ):
        if (d["local"] in valid) != (site.winner in expected):
            raise ValueError("The single-site control changed")
        score["first"] += d["review"] in valid
        for key in ("match", "guarded"):
            score[key] += d[key] is not None
            score[key + "_wrong"] += d[key] is not None and d[key] not in valid
    return score


def replay(root):
    panels = list(datasets(root))
    for mode in ("step", "island", "slip"):
        for seed in range(REPEATS) if mode != "slip" else range(1000, 1000 + REPEATS):
            counts = Counter()
            for _, _, rows in panels:
                counts.update(evaluate(rows, seed, mode))
            yield {"mode": mode, "seed": seed, **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table(args.output, list(replay(args.results)))
