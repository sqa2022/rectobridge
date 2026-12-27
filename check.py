"""Check the public results without downloading either dataset."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from atlas import TEST, split

HERE = Path(__file__).parent / "results"


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def metrics(rows, field, n):
    by_method = defaultdict(dict)
    for row in rows:
        name = row[field]
        key = row["id"]
        assert key not in by_method[name] and split(key.split("-")[0]) == "test"
        by_method[name][key] = [float(row[k]) for k in ["mean_xyz", "within2", "over5"]]
    first = next(iter(by_method.values()))
    for method, values in by_method.items():
        assert len(values) == n and values.keys() == first.keys()
        mean = np.mean(list(values.values()), axis=0)
        print(f"{method:12}  {mean[0]:.4f}  {mean[1]:7.2%}  {mean[2]:7.2%}")
    return by_method


def main():
    print("              mean 3D  within 2    over 5")
    geom = read("geometry")
    for width in ("32", "64", "96"):
        print("Geometry", width)
        model = metrics([r for r in geom if r["width"] == width], "model", 5537)
    print("CT")
    methods = metrics(read("ct"), "method", 80)
    reference = methods["smooth"]
    full = methods["flow"]
    assert full.keys() <= model["bridge"].keys()
    assert Counter(k.split("-")[0] for k in full) == dict.fromkeys(TEST, 10)
    print("Improved", sum(full[k][0] < reference[k][0] for k in full), "of", len(full))
    for name in sorted(TEST):
        print(
            name,
            np.mean(
                [
                    [reference[k][0], full[k][0]]
                    for k in full
                    if k.startswith(name + "-")
                ],
                axis=0,
            ).round(4),
        )
    print("Rendered CT      MAE    Pearson r")
    texture = defaultdict(dict)
    for row in read("texture"):
        name, patch = row["method"], row["id"]
        assert patch in methods[name] and patch not in texture[name]
        texture[name][patch] = [float(row["MAE"]), float(row["correlation"])]
    assert texture.keys() == methods.keys()
    for name, values in texture.items():
        assert values.keys() == full.keys()
        error, corr = np.mean(list(values.values()), axis=0)
        print(f"{name:12} {error:8.4f}   {corr:.4f}")
    fit, baseline = texture["flow"], texture["smooth"]
    print("Lower MAE", sum(fit[k][0] < baseline[k][0] for k in full), "of", len(full))
    print(
        "Higher correlation",
        sum(fit[k][1] > baseline[k][1] for k in full),
        "of",
        len(full),
    )
    print("Irregular masks")
    replay = metrics(read("replay"), "method", 5537)
    assert replay["learned"].keys() == model["bridge"].keys()
    stats = json.loads((HERE / "candidates.json").read_bytes())
    pixels = read("footprint")
    assert len(pixels) == len({r["id"] for r in pixels})
    assert {r["id"] for r in pixels} == {r["id"] for r in stats if r["added"]}
    original = sum(int(r["original"]) for r in pixels)
    proposed = sum(int(r["proposed"]) for r in pixels)
    assert all(
        int(r["lost"]) == 0
        and int(r["proposed"]) - int(r["original"]) == int(r["added"])
        for r in pixels
    )
    print("Drawable samples", original, proposed, f"{proposed / original - 1:+.2%}")
    edits = read("edits")
    assert len(edits) == sum(r["added"] for r in stats)

    def key(row):
        return (row["id"], row["row"], row["col"])

    nodes = {key(row) for row in edits}
    assert len(nodes) == len(edits)
    other = read("support")
    assert all(key(r) in nodes and r["id"] != r["other_patch"] for r in other)
    print(
        "Proposed",
        sum(r["proposed"] for r in stats),
        "of",
        sum(r["holes"] for r in stats),
        "holes",
    )
    print(
        len(nodes),
        "vertices,",
        sum(float(r["distance"]) <= 2 for r in other),
        "near another patch",
    )


if __name__ == "__main__":
    main()
