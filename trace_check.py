"""Check trace tables offline and reproduce the headline numbers."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np

from atlas import TEST
from march import load
from pin_demo import inputs

RESULT = Path(__file__).with_name("results")


def read(name):
    with (RESULT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def grouped(rows, key, methods):
    data = {m: {} for m in methods}
    for r in rows:
        bucket = data[r["method"]]
        assert r[key] not in bucket
        bucket[r[key]] = r
    keys = next(iter(data.values())).keys()
    assert keys and all(d.keys() == keys for d in data.values())
    return data


def stats(data, measure):
    return mean(float(r[measure]) for r in data.values())


def compare(data, first, last):
    a, b = data[first], data[last]
    better = sum(float(b[k]["distance"]) < float(a[k]["distance"]) for k in a)
    print(f"{last} vs {first}: {better}/{len(a)} windows improved")
    for method, values in data.items():
        for r in values.values():
            assert (
                float(r["distance"]) >= 0
                and 0 <= float(r["within2"]) <= 1 - float(r["over5"]) + 1e-6
            )
        print(
            f"  {method:9} {stats(values, 'distance'):.4f} vox   "
            f"{stats(values, 'within2'):.2%} within 2   {stats(values, 'over5'):.2%} over 5"
        )


def main():
    print(sum(x.size for layer in load() for x in layer), "parameters")
    rows = read("growth")
    assert len(rows) == 560
    for name, methods, n in (
        ("point", ["straight", "tensor", "model", "settled"], 97396),
        ("edge", ["straight", "tensor", "model"], 245760),
    ):
        group = grouped((r for r in rows if r["input"] == name), "id", methods)
        for values in group.values():
            assert sum(int(r["count"]) for r in values.values()) == n
            assert len(values) == 80 and {r["scroll"] for r in values.values()} == TEST
            for scroll in TEST:
                assert sum(r["scroll"] == scroll for r in values.values()) == 10
        print(name, n)
        compare(group, "tensor", methods[-1])
    group = grouped(read("sparse"), "id", ["spline", "drape"])
    assert len(group["drape"]) == 9 and group["drape"].keys() == inputs().keys()
    assert all(int(r["count"]) == 193**2 - 49 for r in group["drape"].values())
    compare(group, "spline", "drape")
    examples = {r["case"]: r for r in read("examples")}
    assert len(examples) == 7
    better = sum(float(r["score"]) > float(r["best"]) for r in examples.values())
    for r in examples.values():
        assert float(r["best"]) == float(r[r["top"]])
        assert float(r["coverage"]) + float(r["wrong_sheet"]) >= 0.9999
    print(
        f"Public examples: {better}/7 over prior best. Mean {100 * stats(examples, 'score'):.2f}"
    )
    simulations = grouped(read("simulate"), "case", ["free", "guided"])
    assert simulations["free"].keys() == examples.keys()
    for key, group in simulations.items():
        for case, r in group.items():
            assert int(r["cells"]) + int(r["excluded"]) == int(examples[case]["cells"])
        print(
            f"{key} on common cells: {stats(group, 'score') * 100:.2f}   zero credit {stats(group, 'wrong_sheet'):.2%}"
        )
    for params in load():
        assert all(np.isfinite(p).all() for p in params)


if __name__ == "__main__":
    main()
