"""Compare the CT samples on predicted meshes with those on the hidden ATLAS trace."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from atlas import TEST
from ct_test import load, predict_all
from prepare import Volume
from repair import WEIGHTS


def render(volume, points, pool):
    xyz = np.stack(list(points.values()))
    lo = np.floor(xyz.min(axis=(0, 1, 2))).astype(int)
    hi = np.floor(xyz.max(axis=(0, 1, 2))).astype(int) + 2
    patch = volume.crop(lo, hi, pool)
    if patch is None:
        raise ValueError("Surface outside eligible CT")
    coords = (xyz - lo.astype(np.float32))[..., ::-1].transpose(3, 0, 1, 2)
    values = map_coordinates(patch, coords, order=1, output=np.float32)
    return dict(zip(points, values, strict=True))


def scores(image, reference):
    a, b = image.astype(float), reference.astype(float)
    diff = np.abs(a - b).mean()
    a -= a.mean()
    b -= b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not scale:
        raise ValueError("No contrast on this patch")
    return diff, np.sum(a * b) / scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ribbons", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("chunks"))
    args = parser.parse_args()
    kernel = np.load(WEIGHTS)["64"]
    with ThreadPoolExecutor(4) as pool, args.out.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["scroll", "id", "method", "MAE", "correlation"])
        for row, grid, image in load(args.ribbons, TEST, 10):
            volume = Volume(row["scan"], row["scroll"], args.cache)
            masked = grid.copy()
            masked[:, 24:-24] = np.nan
            predictions = predict_all(masked, image, kernel)
            predictions["reference"] = grid[:, 24:-24]
            cuts = render(volume, predictions, pool)
            ref = cuts.pop("reference")
            for name, cut in cuts.items():
                error, corr = scores(cut, ref)
                writer.writerow(
                    [row["scroll"], row["id"], name, round(error, 7), round(corr, 7)]
                )
            print(row["id"], flush=True)


if __name__ == "__main__":
    main()
