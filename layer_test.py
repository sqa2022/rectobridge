"""Score normal distances on whole held-out transitions with no target inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

from adjacent import field, mesh, nearest, prioritise, probes, select
from layers import DATA, TEST, download, load
from repair import write_mesh
from turn_test import cm2, reference
from winding import SCALE


def candidates(model, profile, mask):
    from next_layer import predict

    dist, conf = predict(model, profile, mask)
    priority = prioritise(mask, conf)
    first = nearest(profile)
    y, x = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    smooth = median_filter(field(mask, first)[y, x], size=3)[mask]
    return {
        "offset": np.full(len(profile), 13),
        "first": first,
        "median": smooth,
        "step": dist,
    }, priority


def record(i, method, group, truth, guess, keep):
    d = np.abs(guess[keep] - truth[keep])
    valid = np.isfinite(d)
    return {
        "source": i,
        "target": i + 1,
        "group": group,
        "method": method,
        "attempts": len(d),
        "hits": int(valid.sum()),
        "within2": int((d <= 2).sum()),
        "over6": int(((d > 6) & valid).sum()),
        "capped_sum": round(np.minimum(d, 15).sum(dtype="f8"), 5),
        "median": round(float(np.median(d[valid])), 5),
    }


def evaluate(i, folder, model):
    profile, mask, truth = load(folder, i)
    guesses, priority = candidates(model, profile, mask)
    for f in (1, 0.5, 0.25, 0.1):
        keep = select(priority, f)
        for name, d in guesses.items():
            yield record(i, name, int(f * 100), truth, d, keep)


def export(i, folder, model, root, out):
    profile, mask, truth = load(folder, i)
    guesses, priority = candidates(model, profile, mask)
    download(root, i)
    g = reference(root, f"0139_w{i:03}")
    check, p, n = probes(g)
    np.testing.assert_array_equal(check, mask)
    for f in (0.5, 0.25):
        k = int(100 * f)
        q = mesh(p, n, mask, guesses["step"], select(priority, f))
        valid = q[..., 2] > 0
        use = valid[mask]
        name = f"PHerc0139_w{i:03}-to-{i + 1:03}-top{k}.tifxyz"
        write_mesh(out / name, q, scale=SCALE)
        row = record(i, "step", k, truth, guesses["step"], use)
        yield dict(
            **row, source_cm2=round(cm2(g, mask), 6), kept_cm2=round(cm2(g, valid), 6)
        )


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = None
        for r in rows:
            if w is None:
                w = csv.DictWriter(f, list(r), lineterminator="\n")
                w.writeheader()
            w.writerow(r)
            f.flush()


def main():
    import torch

    from next_layer import WEIGHTS, read_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument(
        "--meshes",
        type=Path,
        help="Export review patches and score their actual footprint",
    )
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--source", type=int, choices=TEST)
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = read_model(args.weights)
    sources = [args.source] if args.source else TEST
    if args.meshes:
        fn = (
            r
            for i in sources
            for r in export(i, args.data, model, args.refs, args.meshes)
        )
    else:
        fn = (r for i in sources for r in evaluate(i, args.data, model))
    write(args.scores, fn)


if __name__ == "__main__":
    main()
