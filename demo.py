"""Replay one masked strip, compare it to its hidden nodes, and save the output."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bridge import banks, bounds, frame, sample
from geometry import predict
from refine import solve
from repair import WEIGHTS, write_mesh
from review import write_review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ct", action="store_true", help="Fetch the local CT neighbourhood for this example"
    )
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(Path(__file__).with_name("example.npz")) as data:
        row = json.loads(str(data["meta"]))
        grid = data["xyz"]
    masked = grid.copy()
    masked[:, 24:88] = -1
    weights = np.load(WEIGHTS)["64"]
    a, b = banks(masked)
    line, c, n = frame(a, b, 64)
    predictions = {"chord": line, "bridge": predict(a, b, weights)}
    if args.ct:
        from prepare import Volume

        vol = Volume(row["scan"], row["scroll"], args.cache)
        lo, hi = bounds(c, n)
        with ThreadPoolExecutor(5) as workers:
            scan = vol.crop(lo, hi, workers)
        if scan is None:
            raise ValueError("Outside eligible volume")
        image = sample(scan, lo, c, n).astype(np.float16)
        predictions["flow"] = solve(masked, weights, image)
    print(row["id"])
    write_mesh(args.out / "masked", masked)
    truth = grid[:, 24:88]
    for name, points in predictions.items():
        corrected = masked.copy()
        corrected[:, 24:88] = points
        write_mesh(args.out / name, corrected)
        err = np.linalg.norm(points - truth, axis=-1)
        print(
            f"{name:>8}   mean {err.mean():.3f} voxels    within 2 voxels {(err <= 2).mean():.1%}"
        )
    if args.ct:
        write_review(args.out / "review.html", masked, weights, image, predictions["flow"], truth)


if __name__ == "__main__":
    main()
