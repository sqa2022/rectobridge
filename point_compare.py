"""Run the offline JavaScript tracer and the Python point baselines on identical cubes."""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from growth_test import point_scores
from march import load, unit
from point import unfold
from point_cases import Crops, cases
from relax import settle


def packed(weights):
    return b"".join(a.astype("<f4").tobytes() for layer in weights for a in layer)


class Tracer:
    def __init__(self, weights, snap=False):
        runner = Path(__file__).with_name("point_batch.js")
        self.proc = subprocess.Popen(
            ["node", runner, *(["--snap"] if snap else [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.proc.stdin.write(packed(weights))
        if snap:
            self.proc.stdin.write(packed(load(Path(__file__).with_name("point.npz"))))

    def trace(self, volume, seed):
        if volume.shape != (129,) * 3 or volume.dtype != np.uint8 or seed.shape != (3,):
            raise ValueError("Wrong input")
        self.proc.stdin.write(seed.astype("<f8").tobytes())
        self.proc.stdin.write(volume.tobytes())
        self.proc.stdin.flush()
        result = np.frombuffer(
            self.proc.stdout.read((2 + 41 * 41 * 3) * 8), dtype="<f8"
        )
        return result[2:].reshape((41, 41, 3)), result[0], result[1]

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self.proc.wait() and kind is None:
            raise RuntimeError("Node failed")


def previous(weights, volume, point):
    mesh = unfold(volume, point.astype("f"), 20, weights)
    fixed = np.zeros((41, 41), bool)
    fixed[20, 20] = True
    return settle(volume, mesh, weights, fixed, passes=2, screen=0.03)


def predictions(tracer, weights, volume, point, offset):
    if not offset:
        for choice in ["straight", "tensor"]:
            yield (
                choice,
                unfold(volume, point.astype("f"), 20, weights, method=choice),
                None,
                None,
            )
    yield "settled", previous(weights, volume, point), None, None
    yield "rings", *tracer.trace(volume, point)


def evaluate(cache, output, fetch=False, snap=False):
    weights = load()
    crops = Crops(cache, fetch)
    with output.open("x", newline="") as f, Tracer(weights, snap) as tracer:
        tab = csv.writer(f, lineterminator="\n")
        tab.writerow(
            [
                "scroll",
                "id",
                "available",
                "offset",
                "method",
                "n",
                "distance",
                "within2",
                "over5",
                "p95",
                "extreme",
                "ms",
                "strength",
            ]
        )
        for i, (row, xyz) in enumerate(cases()):
            centre = xyz[24, 56]
            origin = np.rint(centre).astype(int) - 64
            v, mask = crops.read(row, origin)
            normal = unit(
                np.cross(xyz[24, 57] - xyz[24, 55], xyz[25, 56] - xyz[23, 56])
            )
            for offset in (0, -2, 2):
                seed = centre + offset * normal - origin
                variants = (
                    [("snap", *tracer.trace(v, seed))]
                    if snap
                    else predictions(tracer, weights, v, seed, offset)
                )
                for method, g, ms, strength in variants:
                    if np.linalg.norm(g[20, 20] - seed) > (2.5001 if snap else 0.0001):
                        raise ValueError(row["id"])
                    result = point_scores(xyz, centre, g + origin, 20)
                    tab.writerow(
                        [
                            row["scroll"],
                            row["id"],
                            mask.mean(),
                            offset,
                            method,
                            *result,
                            ms,
                            strength,
                        ]
                    )
            if i % 10 == 9:
                print(i + 1, row["scroll"], flush=True)
                f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--snap", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.output, a.fetch, a.snap)
