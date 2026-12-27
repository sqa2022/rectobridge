"""Count drawable pixels before and after candidate fills and render one matched pair."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from field import SCAN, centres, sample_scan
from prepare import Volume
from unroll import pixels
from workbench import datasets

EXAMPLE = "PHerc0800-x03168-y06355-z11806"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "footprint.csv").open("w", newline="") as scores:
        writer = csv.writer(scores)
        writer.writerow(["id", "original", "proposed", "added", "lost"])
        for key, grid, _, mesh, points in datasets(a.shards, a.results):
            if not points:
                continue
            before = pixels(grid)[2]
            after = pixels(mesh)[2]
            writer.writerow(
                [
                    key,
                    before.sum(),
                    after.sum(),
                    (after & ~before).sum(),
                    (before & ~after).sum(),
                ]
            )
            if key == EXAMPLE:
                volume = Volume(SCAN, "PHerc0800", a.cache)
                groups = centres(np.asarray(points))
                with ThreadPoolExecutor(4) as pool:
                    layers, _, _, _ = sample_scan(mesh, groups, volume, pool)
                # A shared intensity mapping makes unchanged samples identical.
                for name, mask in [("input", before), ("candidate", after)]:
                    Image.fromarray(np.where(mask, layers[1], 0)).save(
                        a.out / (name + "-surface.png")
                    )


if __name__ == "__main__":
    main()
