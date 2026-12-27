"""Compare local layer counts with a second reconstruction of the same scan."""

import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import map_coordinates

from brackets import coordinates
from head_to_head import write_table
from infill import WEIGHTS, inputs, load, local_fit, predict
from infill_study import file

TRIALS = [(46, 47), (47, 48), (48, 49), (49, 50), (47, 49), (48, 50), (47, 50)]


def intersection(origin, direction, folder):
    """Find signed offsets. All four vertices of a reliable cell must be marked 1."""
    from between import hits

    mesh = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], 2).astype(
        "f8"
    )
    mark = tifffile.imread(folder / "mark.tif")
    if mark.shape != mesh.shape[:2]:
        raise ValueError("Mismatched turn and quality map")
    mesh[(mesh <= 0).any(2)] = np.nan
    uv = hits(origin, direction, mesh, uv=True)
    ok = np.isfinite(uv).all(1)
    p = np.column_stack(
        [map_coordinates(a, uv[ok].T, order=1) for a in mesh.transpose(2, 0, 1)]
    )
    depth = np.full(len(origin), np.nan)
    depth[ok] = ((p - origin[ok]) * direction[ok]).sum(1)
    y, x = uv[ok].astype(int).T
    safe = np.zeros(len(origin), bool)
    safe[ok] = (
        (mark[y, x] == 1)
        & (mark[y + 1, x] == 1)
        & (mark[y, x + 1] == 1)
        & (mark[y + 1, x + 1] == 1)
    )
    return depth, safe


def project(origin, direction, turns, numbers):
    hits = [
        intersection(origin, direction, Path(turns) / f"PHerc0139_t{i:03d}")
        for i in numbers
    ]
    return tuple(np.column_stack(arrays) for arrays in zip(*hits))


def reference(h, safe, width, tol=4):
    """Match unique anchors, require every intervening turn and reject extra hits."""
    if (width <= 2 * tol).any():
        raise ValueError("The two anchor windows must be disjoint")
    start = np.abs(h) < tol
    end = np.abs(h - width[:, None]) < tol
    middle = (h > tol) & (h < width[:, None] - tol)
    i, j = start.argmax(1), end.argmax(1)
    eligible = (start.sum(1) == 1) & (end.sum(1) == 1) & (j > i)
    index = np.arange(h.shape[1])
    expected = (i[:, None] < index) & (index < j[:, None])
    eligible &= (middle == expected).all(1)
    inside = start | middle | end
    ordered = np.where(inside[:, :-1] & inside[:, 1:], np.diff(h, axis=1) > 0, True)
    eligible &= ordered.all(1)
    strict = eligible & (~inside | safe).all(1)
    return eligible, strict, middle.sum(1), np.sort(np.where(middle, h, np.inf), axis=1)


def matches(depth, target, radius=2):
    """Maximum ordered one-to-one matches for sorted depths on each ray."""
    # The first remaining estimate can use the earliest remaining compatible
    # target without reducing the largest possible match count.
    remaining = np.isfinite(target)
    count = np.zeros(len(target), int)
    for z in depth.T:
        possible = remaining & (np.abs(target - z[:, None]) <= radius)
        i = np.flatnonzero(possible.any(1))
        remaining[i, possible[i].argmax(1)] = False
        count[i] += 1
    return count


def scores(keep, expected, reference_depth, z):
    y = expected[keep]
    pred = z[keep]
    guessed = np.isfinite(pred).sum(1)
    paired = matches(pred, reference_depth[keep])
    same = y == guessed
    return {
        "n": len(y),
        "same": int(same.sum()),
        "all_within2": int((same & (paired == y)).sum()),
        "expected": int(y.sum()),
        "proposed": int(guessed.sum()),
        "paired": int(paired.sum()),
        "extra": int((guessed - paired).sum()),
        "missed": int((y - paired).sum()),
    }


def rows(a, b, width, h, safe, votes, depth, fixed, baseline):
    count = votes.argmax(1)
    for tol in (2, 3, 4):
        ok, strict, y, truth = reference(h, safe, width, tol)
        for label, keep in (("all", ok), ("read", strict)):
            detail = {
                "lower": a,
                "upper": b,
                "rays": len(width),
                "tolerance": tol,
                "subset": label,
                "fixed_k": fixed.shape[1],
            }
            for name, z in (
                ("constant", fixed),
                ("scroll_between", baseline),
                ("local", depth),
            ):
                yield dict(**detail, method=name, **scores(keep, y, truth, z))
            if tol == 4 and label == "read":
                assert (np.isfinite(depth).sum(1) == count).all()


def audit(a, b, pairs, refs, turns, net):
    import between

    lower, upper = (coordinates(refs / f"0139_w{i:03d}") for i in (a, b))
    rays = between.bracket(lower, upper)
    with np.load(file(pairs, a, b)) as d:
        np.testing.assert_array_equal(d["width"], rays.width)
        np.testing.assert_array_equal(d["mask"], rays.mask)
        lines = np.unpackbits(d["data"], axis=1)
    x = inputs(rays.mask, rays.width, lines)
    _, fixed, _ = predict(net, x, rays.width)
    votes, z, _ = local_fit(net, x, rays.width)
    k = fixed.shape[1]
    baseline = between.solve(rays, lines, k).estimate if k else fixed
    h, safe = project(rays.origin, rays.direction, turns, range(43, 51))
    return list(rows(a, b, rays.width, h, safe, votes, z, fixed, baseline))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("turns", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    net = load(WEIGHTS[23])
    results = []
    for a, b in TRIALS:
        result = audit(a, b, args.pairs, args.refs, args.turns, net)
        print(
            a,
            b,
            [(r["method"], r["same"], r["n"], r["paired"]) for r in result[-3:]],
            flush=True,
        )
        results.extend(result)
    write_table(args.out, results)


if __name__ == "__main__":
    main()
