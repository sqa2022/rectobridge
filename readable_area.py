"""Area remaining under explicit exclusions on a registered PHerc0139 edition."""

import argparse
from pathlib import Path

import numpy as np
import tifffile

from mates import table
from radial import area_cm2
from turn_test import reference


def measure(mesh, marks, review):
    """Remove a quad if any of its four corners fails the specified rule."""
    original = marks == 1
    visible = original & (review == 0)
    return {
        "all_cm2": area_cm2(mesh),
        "source_clear_cm2": area_cm2(np.where(original[..., None], mesh, -1)),
        "both_clear_cm2": area_cm2(np.where(visible[..., None], mesh, -1)),
    }


def areas(root):
    for j in range(1, 119):
        name = f"PHerc0139_t{j:03}"
        mesh = reference(root, name)
        mark = tifffile.imread(root / name / "source-mark.tif")
        review = tifffile.imread(root / name / "review.tif")
        if mark.shape != mesh.shape[:2] or review.shape != mark.shape:
            raise ValueError(f"Mask size mismatch in {name}")
        yield {"turn": j, **measure(mesh, mark, review)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table(args.output, list(areas(args.turns)))
