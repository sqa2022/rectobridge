"""Calibrate normal displacements on the inner registrations of PHerc0139."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from radial_agreement import voluta
from sheet_field import Field
from surface_fit import normals
from turn_test import reference


def features(field, points, normals):
    # An even profile need not be centred if one edge is truncated.
    profile = field.sample(points, normals, half=6, step=2).astype("f") / 255
    u = profile[:, :6]
    v = profile[:, :6:-1]
    diff = v - u
    mean = (u + v) * 0.5
    centre = profile[:, 6:7]
    return np.concatenate(
        [diff, mean, centre, diff * mean, diff * centre, normals, np.ones_like(centre)],
        axis=1,
    )


def learn(field, root, meshes):
    """No t2 input outside W023 through W035. Distances in native voxels."""
    xx = []
    yy = []
    for turn in range(22, 36):
        g = voluta(root, turn, False)
        normals_g = normals(g)
        keep = (g[..., 2] > 0) & (g[..., 2] < 8800)
        points = g[keep][::4]
        n = normals_g[keep][::4]
        delta = np.full(len(points), np.inf)
        for w in (turn, turn + 1):
            if w < 23 or w > 35:
                continue
            ref = reference(meshes, f"0139_w{w:03}")
            idx = ref[..., 2] > 0
            xyz = ref[idx]
            norm = normals(ref)[idx]
            # Intersect the local tangent plane near each calibration vertex.
            dist, nn = cKDTree(xyz).query(points, distance_upper_bound=16)
            nn = nn.clip(max=len(xyz) - 1)
            cosine = (norm[nn] * n).sum(1)
            good = (abs(cosine) > 0.94) & (dist < 16)
            t = ((xyz[nn] - points) * norm[nn]).sum(1) / np.where(good, cosine, 1)
            use = good & (abs(t) < abs(delta))
            delta[use] = t[use]
        ok = abs(delta) < 6
        xx.append(features(field, points[ok], n[ok]))
        yy.append(delta[ok])
    x = np.concatenate(xx).astype("f8")
    y = np.concatenate(yy)
    if len(y) < 5000:
        raise ValueError("Insufficient calibration data")
    weights = np.ones(len(y))
    for _ in range(5):
        w = x.T * weights
        beta = np.linalg.solve(w @ x + len(y) * 0.0003 * np.eye(x.shape[1]), w @ y)
        weights = 1 / np.sqrt(1 + ((x @ beta - y) / 1.5) ** 2)
    print(
        "training vertices",
        len(y),
        "mean absolute error",
        np.abs(y).mean(),
        np.abs(x @ beta - y).mean(),
    )
    return beta.astype("f")


def adjust(field, points, n, beta):
    good = points[..., 2] > 0
    vals = np.zeros(good.shape, "f")
    vals[good] = np.clip(features(field, points[good], n[good]) @ beta, -3.0, 3.0)
    weight = gaussian_filter(good.astype("f"), 0.65)
    smoothed = gaussian_filter(vals, 0.65) / np.maximum(0.01, weight)
    return np.clip(np.where(good, 0.60 * vals + 0.40 * smoothed, 0), -3.0, 3.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["field", "lib", "turns", "refs", "output"]:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    b = learn(Field(a.field, a.lib), a.turns, a.refs)
    print(b)
    with a.output.open("xb") as handle:
        np.save(handle, b)
