"""Use pooled tangent distances with spiral-fit-repair's fibre score."""

import argparse
import json
from pathlib import Path

import numpy as np

from winding_phase import query


def evaluate(scorer, root, fibres, axis, unit):
    centre = axis[:, [0, 2, 1]] * scorer.SCAN / unit
    points = np.concatenate([x for _, x in fibres]) * scorer.SCAN / unit
    rows, near = query(scorer, root, centre, points, unit)
    y = points[:, 1] - np.interp(points[:, 2], centre[:, 0], centre[:, 2])
    x = points[:, 0] - np.interp(points[:, 2], centre[:, 0], centre[:, 1])
    return scorer.score(rows, near, fibres, np.arctan2(y, x), unit)


if __name__ == "__main__":
    from spiralrepair import score

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("axis", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    p.add_argument("unit", type=float)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", type=Path)
    args = p.parse_args()
    only = set(json.loads(args.only.read_bytes())) if args.only else None
    lines = score.fibres(args.db, args.start, args.end, only)
    result = evaluate(score, args.folder, lines, score.umbilicus(args.axis), args.unit)
    args.out.write_text(json.dumps({"pooled": result}))
    print({k: v for k, v in result.items() if k != "per_fibre"})
