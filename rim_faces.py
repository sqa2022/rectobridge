"""Check the subdivided coordinates of every complete input triangle."""

import argparse
from pathlib import Path

import numpy as np

from mates import table
from rim import SCROLLS
from turn_test import reference


def certify(source, result):
    """Verify vertices, edges and NW–SE diagonals with float32 rounding."""
    h, w = source.shape[:2]
    if result.shape != (2 * h - 1, 2 * w - 1, 3):
        raise ValueError("Wrong subdivision size")
    valid = (source > 0).all(-1)

    def check(a, b, mask):
        if not np.all((a == b).all(2) | ~mask):
            raise ValueError("The original surface moved")

    check(result[::2, ::2], source, valid)
    check(
        result[::2, 1::2],
        (source[:, 1:] + source[:, :-1]) * 0.5,
        valid[:, 1:] & valid[:, :-1],
    )
    check(result[1::2, ::2], (source[1:] + source[:-1]) * 0.5, valid[1:] & valid[:-1])
    cells = valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:] & valid[:-1, :-1]
    check(result[1::2, 1::2], (source[1:, 1:] + source[:-1, :-1]) * 0.5, cells)
    return int(valid.sum()), 2 * int(cells.sum())


def run(scroll, original, dense):
    for turn in SCROLLS[scroll][3]:
        name = f"{scroll}_t{turn:03}"
        a = reference(original, name)
        b = reference(dense, name)
        nodes, faces = certify(a, b)
        yield {
            "scroll": scroll,
            "turn": turn,
            "input_nodes": nodes,
            "input_triangles": faces,
            "dense": int((b[..., 2] > 0).sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["original", "dense", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    table(
        a.output, [row for s in SCROLLS for row in run(s, a.original / s, a.dense / s)]
    )
