"""Map VOLUTA-style turns into PHerc0139's native fibre frame for spiralrepair.score."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial.distance import cdist

from turn_test import reference

R2 = "07879b588bd883d45722d11a1d7fabd291938eef9e7a96da45adba8e6d749db2"


def register(points, fit, *, inverse):
    """Apply the r2 similarity and its residual spline, in XYZ voxel units."""
    m = np.eye(4)
    m[:3] = fit["transformation_matrix"]
    warp = fit["deformation"]
    if inverse:
        m = np.linalg.inv(m)
        warp = warp["inverse"]

    centre = np.asarray(warp["centre"])
    scale = warp["scale"]
    controls = np.asarray(warp["control_points"])
    weights = np.asarray(warp["weights"]) / scale
    bias, *linear = warp["affine"]
    a = m[:3, :3].T + np.asarray(linear) / scale
    b = m[:3, 3] + bias - (centre / scale) @ linear
    out = np.empty(points.shape, dtype=float)
    for i in range(0, len(points), 4096):
        q = points[i : i + 4096]
        out[i : i + len(q)] = q @ a + b - cdist(q, controls) @ weights
    return out


def check(fit):
    fixed = np.array(fit["fixed_landmarks"])
    moving = np.array(fit["moving_landmarks"])
    mapped = register(fixed, fit, inverse=True)
    back = register(mapped, fit, inverse=False)
    distance = np.linalg.norm(mapped - moving, axis=1)
    error = np.linalg.norm(back - fixed, axis=1)
    if not (np.max(distance) < 5 and np.max(error) < 0.01):
        raise ValueError("Unexpected landmark residual or round trip")
    print(len(fixed), "landmarks, max round trip in fixed voxels", error.max())


def convert(source, target, transform, workers):
    raw = transform.read_bytes()
    if hashlib.sha256(raw).hexdigest() != R2:
        raise ValueError("Expected 20260102150214-to-20250728140407-r2")
    fit = json.loads(raw)
    check(fit)
    target.mkdir(parents=True, exist_ok=False)

    def turn(j):
        name = f"PHerc0139_t{j:03}"
        q = reference(source, name)
        valid = (q > 0).all(axis=-1)
        q[valid] = register(q[valid], fit, inverse=True)
        folder = target / name
        folder.mkdir()
        for k, c in enumerate("xyz"):
            tifffile.imwrite(folder / (c + ".tif"), q[..., k], metadata=None)
        return int(valid.sum())

    with ThreadPoolExecutor(workers) as pool:
        print("registered vertices", sum(pool.map(turn, range(1, 119))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "transform"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    convert(args.source, args.target, args.transform, args.workers)
