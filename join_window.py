"""Make one local TIFXYZ crossing using two extracted Sheetwalk windings."""

import argparse
from pathlib import Path

from windingjoin.geometry import grid
from window_align import attempt
from window_replay import export

VOXEL_UM = {"0139": 9.596, "0211": 9.362, "1447": 8.64}


def join(code, outside, inside, row, target):
    """Read the original TIFF grids, flipping columns for display."""
    left, right = (grid(folder, VOXEL_UM[code]) for folder in (outside, inside))
    result = attempt(left, right, row)
    error = export(target, result, left, right, code, row)
    return result[-1][0], error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=VOXEL_UM)
    parser.add_argument("outside", type=Path)
    parser.add_argument("inside", type=Path)
    parser.add_argument("row", type=float, help="Row in the inner winding (zero-based)")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    n, err = join(args.code, args.outside, args.inside, args.row, args.target)
    print(n, "nodes, maximum read-back error", err, "voxels")
