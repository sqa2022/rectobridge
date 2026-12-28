"""Map a reference turn onto a patch of an independent flat strip, ray by ray."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from leaf_rays import transfer
from mates import table
from radial_agreement import voluta
from turn_test import reference


def align(points, mesh, cx, cy):
    """Address an unordered set of XYZ samples through a dense lattice of scan rays."""
    x, y, z = points.astype("f8").T
    theta = np.arctan2(x - cx, y - cy)
    theta = theta[0] + (theta - theta[0] + np.pi) % (2 * np.pi) - np.pi
    r = np.hypot(x - cx, y - cy)
    if np.ptp(theta) >= np.pi - 0.01 or np.ptp(z) > 4000 or r.min() < 50:
        raise ValueError("Expected a local crop clear of the scroll axis")
    ds = 2 / r.max()
    ys = np.arange(np.floor(z.min()) - 2, z.max() + 4, 2.0)
    xs = np.arange(theta.min() - ds, theta.max() + ds * 2, ds)
    if len(xs) * len(ys) > 2_100_000:
        raise ValueError("Too many candidate rays")
    # Split by Z to bound the face-candidate buffer on very wide flat crops.
    parts = [
        transfer(mesh, band, xs, cx, cy)
        for band in np.array_split(ys, 1 + len(ys) * len(xs) // 300000)
    ]
    radius, uv = (np.concatenate(v) for v in zip(*parts, strict=True))
    yx = ((z - ys[0]) * 0.5, (theta - xs[0]) / ds)

    def sample(v):
        return map_coordinates(v, yx, order=1)

    dr = sample(radius) - r
    # No interpolation across a hole or a cut where the ray changes sheets.
    second = sample(radius**2)
    dr[second - (dr + r) ** 2 > 9] = np.nan
    return dr, np.stack([sample(u) for u in uv.transpose(2, 0, 1)])


def compare(src, tid, root, fitted, ink, dest):
    with np.load(src) as data:
        ok = data["valid"]
        pt = data["xyz"][ok]
    name = f"PHerc0139_t{tid:03}"
    base = voluta(root, tid, False)
    after = reference(fitted, name)
    old, uv = align(pt, base, 3050, 3500)
    new, _ = align(pt, after, 3050, 3500)
    with Image.open(ink / (name + ".jpg")) as im:
        image = np.array(im.convert("L"))
    if image.shape != tuple(np.array(base.shape[:2]) * 4):
        raise ValueError("Wrong reference ink dimensions")
    studio = map_coordinates(image, uv * 4, order=1)

    def filled(data, default):
        a = np.full(ok.shape, default, dtype=data.dtype)
        a[ok] = data
        return a

    orientation = filled(np.where(np.isfinite(old), uv[1], np.nan), np.nan)
    with (dest / (src.stem + ".npz")).open("xb") as out:
        np.savez_compressed(
            out,
            studio=filled(studio, 255),
            old=filled(old.astype("f"), np.nan),
            new=filled(new.astype("f"), np.nan),
            turn=tid,
            flip=np.nanmedian(np.diff(orientation, axis=1)) < 0,
        )
    both = np.isfinite(old) & np.isfinite(new)
    return {
        "crop": src.stem,
        "turn": tid,
        "ct": len(pt),
        "common": int(both.sum()),
        "original3": int((abs(old[both]) <= 3).sum()),
        "adjusted3": int((abs(new[both]) <= 3).sum()),
        "original_median": np.median(abs(old[both])),
        "adjusted_median": np.median(abs(new[both])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("crops", "turns", "fitted", "ink", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--matches",
        nargs="+",
        type=int,
        required=True,
        help="One reference ID per crop in filename order",
    )
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for src, tid in zip(sorted(a.crops.glob("*.npz")), a.matches, strict=True):
        rows.append(compare(src, tid, a.turns, a.fitted, a.ink, a.dest))
        print(rows[-1], flush=True)
    table(a.dest / "comparison.csv", rows)
