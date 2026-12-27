"""Walk two layers along fixed source normals using a fitted W057 control lattice."""

import argparse
from pathlib import Path

import numpy as np

from adjacent import mesh, nearest, prioritise, probes, select, signal
from crossings import depth
from layer_test import record, write
from layers import download
from repair import read_mesh, write_mesh
from turn_test import reference
from winding import SCALE


def shift(profiles, distance):
    centre = np.clip(np.rint(distance).astype(int), 1, 45)
    return np.take_along_axis(profiles, centre[:, None] + np.arange(65), axis=1), centre


def advance(model, profiles, mask):
    from next_layer import predict

    initial = profiles[:, :65]
    d1, conf1 = predict(model, initial, mask)
    second, origin = shift(profiles, d1)
    delta, conf2 = predict(model, second, mask)
    return [
        (d1, prioritise(mask, conf1)),
        (origin + delta, prioritise(mask, conf1 * conf2)),
    ]


def report(refs, p, n, profiles, steps):
    first = nearest(profiles[:, :65])
    second, origin = shift(profiles, first)
    baseline = [first, origin + nearest(second)]
    for j, (d, priority) in enumerate(steps):
        i = 58 + j
        download(refs, i)
        truth = depth(p, n, reference(refs, f"0139_w{i:03}"), limit=45 * (j + 1))
        for f in [1, 0.5, 0.25, 0.1]:
            keep = select(priority, f)
            for name, dist in (("first", baseline[j]), ("step", d)):
                yield {**record(57, name, int(f * 100), truth, dist, keep), "target": i}


def main():
    import torch

    from next_layer import read_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="W057 fit from winding.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    parser.add_argument("--profiles", type=Path, help="Optional 110-channel m7 cache")
    parser.add_argument(
        "--score",
        type=Path,
        help="After export, read the targets and write comparison CSV",
    )
    parser.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    parser.add_argument("--keep", type=float, default=0.25)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    g, meta = read_mesh(args.fit, native=False)
    if not np.allclose(meta["scale"], SCALE, rtol=0.02):
        raise ValueError("Expected a native PHerc0139 t2 surface")
    mask, p, n = probes(g)
    profiles = signal(g, p, n, args.cache, args.profiles, reach=90)
    steps = advance(read_model(), profiles, mask)
    for j, (dist, priority) in enumerate(steps):
        q = mesh(p, n, mask, dist, select(priority, args.keep))
        write_mesh(args.out / f"from-057-to-{58 + j:03}.tifxyz", q, meta, scale=SCALE)
    if args.score:
        write(args.score, report(args.refs, p, n, profiles, steps))


if __name__ == "__main__":
    main()
