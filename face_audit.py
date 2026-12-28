"""Check preservation, face connectivity and seam pitch in expanded grids."""

import argparse

import numpy as np
from scipy.ndimage import label


def seam(before, after):
    valid = before[..., 2] > 0
    i, j = np.argwhere(valid)[0]
    hits = np.argwhere((after == before[i, j]).all(-1))
    if len(hits) != 1:
        raise ValueError("Original point missing or repeated")
    y, x = hits[0] - [i, j]
    h, w = before.shape[:2]
    if y < 0 or x < 0 or y + h > len(after) or x + w > after.shape[1]:
        raise ValueError("Original extent changed")
    base = after[y : y + h, x : x + w]
    if not np.array_equal(before[valid], base[valid]):
        raise ValueError("A base vertex moved")
    q = after[..., 2] > 0
    faces = q[1:, 1:] & q[:-1, 1:] & q[1:, :-1] & q[:-1, :-1]
    if label(faces)[1] != 1:
        raise ValueError("Disconnected faces")
    orig = np.zeros_like(q)
    orig[y : y + h, x : x + w] = valid
    edges = []
    for k in (0, 1):
        s, v, u = (np.swapaxes(a, 0, k) for a in (after, q, orig))
        crossing = v[1:] & v[:-1] & (u[1:] != u[:-1])
        edges.append(np.linalg.norm(s[1:][crossing] - s[:-1][crossing], axis=-1))
    return np.concatenate(edges)


def audit(src, dst):
    with np.load(src, allow_pickle=False) as a, np.load(dst, allow_pickle=False) as b:
        if a.files != b.files:
            raise ValueError("Chart list changed")
        for key in a.files:
            before, after = a[key], b[key]
            if np.array_equal(before, after):
                continue
            edges = seam(before, after)
            if not len(edges) or not np.all((edges >= 7.99) & (edges <= 11.32)):
                raise ValueError(f"Invalid seam in {key}")
            yield edges


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", nargs="+", help="one or more input.npz grown.npz pairs")
    args = p.parse_args()
    if len(args.pairs) % 2:
        p.error("Supply both input and extended archives")
    runs = [
        edge
        for a, b in zip(args.pairs[::2], args.pairs[1::2], strict=True)
        for edge in audit(a, b)
    ]
    print("extended", len(runs))
    if runs:
        e = np.concatenate(runs)
        print("seam edges", len(e), "min/median/max", np.percentile(e, [0, 50, 100]))
