"""Trace each half-pitch sample back to its support and the source editor's warnings."""

import argparse
from pathlib import Path

import numpy as np
import tifffile

from mates import table
from rim import SCROLLS

# A bit set describes at least one corner of the sample's parent cell.
PAPER, HOLE, STRETCH, WINDING, FIRST, SECOND, CAUTION, UNKNOWN = (
    1 << i for i in range(8)
)


def caution(scroll, turn, z):
    """Known numbering problems reported in the source releases, in native planes."""
    if scroll == "PHercParis4":
        floor = 41000 if turn >= 86 else 29000 if turn >= 69 else 28000
        return z < floor
    if scroll == "PHerc0332":
        return ((turn <= 13) & (z < 27200)) | ((39 <= turn <= 49) & (z > 32000))
    return np.zeros(z.shape, bool)


def inherit(values):
    """Copy corner bits to edges and centres. Missing sites are masked later."""
    h, w = values.shape
    out = np.empty((2 * h - 1, 2 * w - 1), np.uint8)
    out[::2, ::2] = values
    out[::2, 1::2] = values[:, :-1] | values[:, 1:]
    out[1::2] = out[:-2:2] | out[2::2]
    return out


def annotate(mark, valid, growth, z, warning):
    if (
        mark.shape != valid.shape
        or growth.shape != valid.shape
        or z.shape != tuple(2 * n - 1 for n in mark.shape)
    ):
        raise ValueError("Incompatible support lattices")
    if mark.max() > 4 or growth.max() > 2 or (growth[valid] != 0).any():
        raise ValueError("Unexpected or conflicting marks")
    if not np.array_equal(z[::2, ::2] > 0, valid | (growth > 0)):
        raise ValueError("Dense nodes disagree with the source and growth masks")
    bits = np.where(
        valid, np.array([UNKNOWN, PAPER, HOLE, STRETCH, WINDING], "u1")[mark], 0
    ).astype("u1")
    bits[growth == 1] = FIRST
    bits[growth == 2] = SECOND
    flags = inherit(bits)
    flags[warning] |= CAUTION
    flags[z <= 0] = 0
    return flags


def export(scroll, source, refined, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for turn in SCROLLS[scroll][3]:
        name = f"{scroll}_t{turn:03}"
        mark = tifffile.imread(source / name / "mark.tif")
        valid = tifffile.imread(source / name / "z.tif") > 0
        added = tifffile.imread(refined / name / "growth.tif")
        z = tifffile.imread(refined / name / "z.tif")
        flags = annotate(mark, valid, added, z, caution(scroll, turn, z))
        target = folder / (name + ".tif")
        tifffile.imwrite(target, flags, metadata=None, compression="deflate")
        if not np.array_equal(flags, tifffile.imread(target)):
            raise OSError("Support map failed to round-trip")
        yield {
            "scroll": scroll,
            "turn": turn,
            "dense": int((flags > 0).sum()),
            "paper_only": int((flags == PAPER).sum()),
            "first": int(((flags & FIRST) != 0).sum()),
            "second": int(((flags & SECOND) != 0).sum()),
            "flagged_input": int(
                ((flags & (HOLE | STRETCH | WINDING | UNKNOWN)) != 0).sum()
            ),
            "caution": int(((flags & CAUTION) != 0).sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll", choices=SCROLLS)
    for k in ("source", "refined", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    table(a.out / "support.csv", list(export(a.scroll, a.source, a.refined, a.out)))
