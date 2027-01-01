"""Replay FiberJoin panels with independently ordered banks of each gap."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from layer_order import decide
from layer_section import Layer
from mates import table
from tear import rank
from tear_score import FILES


@dataclass
class Panel:
    near: np.ndarray
    far: np.ndarray
    ids: np.ndarray
    strength: np.ndarray
    distance: np.ndarray

    def predict(self):
        return decide(self.near, self.far, self.ids, self.strength, self.distance)

    def subset(self, keep, remove=False):
        """Withdraw candidates, optionally removing their physical surfaces too."""
        rows = np.ones(len(self.far), bool)
        if remove:
            rows[self.ids[~keep]] = False
        ids = (rows.cumsum() - 1)[self.ids[keep]]
        return Panel(
            self.near, self.far[rows], ids, self.strength[keep], self.distance[keep]
        )

    def shuffled(self, rng):
        # Both surface catalogues and the shortlist get unrelated permutations.
        perm = rng.permutation(len(self.far))
        choice = rng.permutation(len(self.ids))
        panel = Panel(
            rng.permuted(self.near, axis=0),
            self.far[perm],
            np.argsort(perm)[self.ids[choice]],
            self.strength[choice],
            self.distance[choice],
        )
        return panel, choice


def read_layers(cache, spec):
    spacing = spec["voxel_um"] * 2 ** spec["level"] / 1000
    layers = {}
    for item in spec["segments"]:
        name = item["name"]
        path = cache / name
        meta = json.loads((path / f"{spec['level']}.json").read_bytes())
        axes = []
        for axis in "xyz":
            with Image.open(path / (axis + ".tif")) as im:
                axes.append(np.asarray(im))
        xyz = np.stack(axes, axis=-1).astype(np.float32, copy=False)
        xyz *= spec["voxel_um"] / 1000
        pitch = spacing * meta["shape"][1] / xyz.shape[0]
        layers[name] = Layer(xyz, pitch)
    return layers, spacing


def locate(layers, spacing, trial):
    return layers[trial["source"]].front(
        trial["side"],
        trial["edge"] * spacing,
        trial["centre"] * spacing,
        trial.get("strip_mm", (24,))[0],
        trial["gap_mm"],
    )


def measure(layers, spacing, trial):
    """Locate both flanks, stripping file names before the numerical comparison."""
    front = locate(layers, spacing, trial)
    near = front.bank(layers.values(), False)
    far = front.bank(layers.values(), True)
    lookup = {name: i for i, name in enumerate(layers)}
    return Panel(
        near,
        far,
        np.array([lookup[k] for k in trial["names"]]),
        np.array(trial["strength"]),
        np.array(trial["from_extension_um"]),
    )


def verify(panel, prediction, rng):
    shuffled, order = panel.shuffled(rng)
    other = shuffled.predict()

    def back(index):
        return None if index is None else order[index]

    if (
        prediction.review != back(other.review)
        or prediction.match != back(other.match)
        or not np.allclose(prediction.scores[order], other.scores, rtol=0, atol=1e-10)
        or not np.array_equal(prediction.witnesses[order], other.witnesses)
    ):
        raise AssertionError("Decision changed under permutation")


def stress(panel, source, right, rng):
    """Perturb depth estimates and omit one non-target layer on each bank."""

    def run(a, b):
        prediction = decide(a, b, panel.ids, panel.strength, panel.distance)
        call = prediction.match
        return np.array(
            [
                prediction.review is not None and right[prediction.review],
                call is not None,
                call is not None and not right[call],
            ],
            dtype=int,
        )

    near, far = panel.near, panel.far
    noise = run(*(x + rng.normal(0, 0.02, x.shape) for x in (near, far)))
    holes = run(*(np.where(rng.random(x.shape) < 0.1, np.nan, x) for x in (near, far)))
    left = np.delete(np.arange(len(near)), source)
    other = np.setdiff1d(np.arange(len(far)), panel.ids[right])
    loss = np.zeros(3, int)
    repeats = 10 if len(left) and len(other) else 0
    for _ in range(repeats):
        a, b = near.copy(), far.copy()
        a[rng.choice(left)] = np.nan
        b[rng.choice(other)] = np.nan
        loss += run(a, b)
    return {
        "omission_trials": repeats,
        **{
            f"{tag}_{field}": int(value)
            for tag, result in (("noise", noise), ("holes", holes), ("omission", loss))
            for field, value in zip(("first", "called", "wrong"), result, strict=True)
        },
    }


def evaluate(panel, right, rng):
    prediction = panel.predict()
    verify(panel, prediction, rng)
    prior, _ = rank(panel.strength, panel.distance)
    layers = decide(panel.near, panel.far, panel.ids)
    limited = Panel(
        panel.near,
        panel.far[panel.ids],
        np.arange(len(panel.ids)),
        panel.strength,
        panel.distance,
    ).predict()

    # Read the key only after all predictions on the intact stack.
    right = np.asarray(right, bool)
    if len(right) != len(panel.ids) or not right.any():
        raise ValueError("Invalid answer key")

    def hit(i):
        return int(i is not None and right[i])

    removed = panel.subset(~right, remove=True).predict()
    unlisted = panel.subset(~right).predict()
    return {
        "fixed": hit(prior),
        "order_only": hit(layers.review),
        "shortlist_only": hit(limited.review),
        "first": hit(prediction.review),
        "called": int(prediction.match is not None),
        "correct": hit(prediction.match),
        "unlisted_called": int(unlisted.match is not None),
        "removed_called": int(removed.match is not None),
    }


def panels(root):
    for filename in FILES:
        name = Path(filename).stem.split("_")[-1]
        yield (
            name,
            "tear",
            root / "examples" / "tears" / f"{name}.json",
            root / "results" / "0.3.0" / filename,
        )
    for name in ("PHerc0139", "PHerc0172", "PHerc1667"):
        for gap in [2, 5]:
            yield (
                name,
                f"{gap}mm",
                root / "examples" / f"{name}.json",
                root / "results" / f"fresh_{name}_{gap}mm.json",
            )


def cache_key(name, case):
    return name + ("gap" if case != "tear" and name != "PHerc1667" else "")


def evaluate_all(root, cache):
    rng = np.random.default_rng(713)
    previous = None
    for name, case, config, path in panels(root):
        key = cache_key(name, case)
        if key != previous:
            spec = json.loads(config.read_bytes())
            layers, spacing = read_layers(cache / key, spec)
            previous = key
        trials = json.loads(path.read_bytes())["trials"]
        for i, trial in enumerate(trials):
            panel = measure(layers, spacing, trial)
            scores = evaluate(panel, trial["right"], rng)
            source = list(layers).index(trial["source"])
            perturb = stress(panel, source, np.asarray(trial["right"], bool), rng)
            yield {"scroll": name, "case": case, "index": i, **scores, **perturb}


def summarize(rows):
    for scroll, case in dict.fromkeys((r["scroll"], r["case"]) for r in rows):
        batch = [r for r in rows if r["scroll"] == scroll and r["case"] == case]
        total = {
            k: sum(r[k] for r in batch)
            for k in batch[0]
            if k not in ("scroll", "case", "index")
        }
        yield {"scroll": scroll, "case": case, "trials": len(batch), **total}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fiberjoin", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = list(evaluate_all(args.fiberjoin, args.cache))
    args.output.mkdir(exist_ok=True, parents=True)
    table(args.output / "layer-trials.csv", rows)
    table(args.output / "layer-order.csv", list(summarize(rows)))
