"""Learn local bending costs at the native mesh resolution from unbroken ATLAS surfaces."""

import argparse
from pathlib import Path

import numpy as np

from prepare import index


def fit(folder):
    offsets = np.indices((3, 3)).reshape(2, 9).T - 1
    affine = np.column_stack([np.ones(9), offsets])
    residual = np.eye(9) - affine @ np.linalg.pinv(affine)
    moments = np.zeros((9, 9))
    samples = 0
    for row in index(folder):
        if row["split"] != "train":
            continue
        a = np.load(folder / (row["id"] + ".npy"))
        # A fixed lattice of interior centres. No CT intensities or test data.
        y, x = np.mgrid[8:40:3, 8:104:5].reshape(2, -1, 1)
        dy, dx = offsets.T
        patch = a[y + dy, x + dx].transpose(0, 2, 1).reshape(-1, 9).astype(float)
        bends = patch @ residual
        moments += bends.T @ bends
        samples += len(y) * 3
    cov = moments / samples
    orbit = []
    for k in range(4):
        mat = np.rot90(np.arange(9).reshape(3, 3), k)
        for mapping in (mat, mat.T):
            ids = mapping.ravel()
            orbit.append(cov[ids][:, ids])
    gram = np.mean(orbit, axis=0)
    precision = np.linalg.inv(gram + 0.01 * np.trace(gram) / 6 * np.eye(9))
    print(samples // 3, "neighbourhoods")
    return (residual @ precision @ residual)[None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strips", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    np.save(args.output, fit(args.strips))
