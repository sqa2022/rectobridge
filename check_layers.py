"""Verify the point counts, retained TIFXYZ masks and paired scores offline."""

import csv
import io
import json
import zipfile

import numpy as np
import tifffile

from layers import ALL, DATA, DEV, ROOT, TEST, TRAIN

OUT = ROOT / "results"


def rows(name):
    with (OUT / name).open() as f:
        return [
            {
                k: int(v)
                if k
                in {"source", "target", "group", "hits", "attempts", "over6", "within2"}
                else v
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def tally(records, method, frac):
    chosen = [r for r in records if r["group"] == frac and r["method"] == method]
    assert sorted(r["source"] for r in chosen) == list(TEST)
    n, h, ok, big = [
        sum(r[k] for r in chosen) for k in ("attempts", "hits", "within2", "over6")
    ]
    print(
        f"{method:>7} {frac:3}%   within 2 {ok:,} / {n:,} ({ok / n:.2%})   over 6 among hits {big:,} / {h:,} ({big / h:.2%})"
    )
    return np.array([r["within2"] / r["attempts"] for r in chosen])


def check():
    summary = {}
    for i in ALL:
        with np.load(DATA / f"w{i:03}.npz") as z:
            a, y, mask = z["counts"], z["depth"], z["mask"]
            assert a.shape == (mask.sum(), 65) and a.max() <= 9 and len(y) == len(a)
            assert np.all((y > 0) & ((y <= 45) | np.isposinf(y)))
            summary[i] = len(y), int(np.isfinite(y).sum())
    for group in (TRAIN, [DEV], TEST, ALL):
        print(
            len(group),
            "pairs, rays and hits",
            np.sum([summary[i] for i in group], axis=0),
        )
    scores = rows("crossings.csv")
    assert len(scores) == len(TEST) * 16
    for r in scores:
        n, h = summary[r["source"]]
        assert r["target"] == r["source"] + 1
        assert (r["group"] * n + 99) // 100 == r["attempts"]
        assert r["within2"] + r["over6"] <= r["hits"] <= r["attempts"]
        if r["group"] == 100:
            assert h == r["hits"]
    for frac in [100, 50, 25, 10]:
        first = tally(scores, "first", frac)
        fitted = tally(scores, "step", frac)
        if frac == 100:
            print(
                "Better than first ridge on",
                int((fitted > first).sum()),
                "of",
                len(first),
            )
    patches = rows("patches.csv")
    with zipfile.ZipFile(OUT / "review-patches.zip") as z:
        assert len(z.namelist()) == 2 + 4 * len(TEST) * 2
        for row in patches:
            i, k = row["source"], row["group"]
            path = f"PHerc0139_w{i:03}-to-{i + 1:03}-top{k}.tifxyz"
            meta = json.loads(z.read(path + "/meta.json"))
            assert meta["uuid"] == path
            xyz = np.stack(
                [tifffile.imread(io.BytesIO(z.read(f"{path}/{a}.tif"))) for a in "xyz"],
                axis=-1,
            )
            ok = xyz[..., 2] > 0
            assert ok.sum() == row["attempts"] and np.all(xyz[~ok] == -1)
            np.testing.assert_allclose([xyz[ok].min(0), xyz[ok].max(0)], meta["bbox"])
    for frac in (25, 50):
        tally(patches, "step", frac)
        area = sum(float(r["kept_cm2"]) for r in patches if r["group"] == frac)
        print(f"Retained {area:.2f} cm^2 on the source meshes")
    with zipfile.ZipFile(OUT / "next-sheet.zip") as z:
        assert len(z.namelist()) == 7 and z.testzip() is None
        with (
            np.load(io.BytesIO(z.read("w058-m7.npz"))) as cached,
            np.load(DATA / "w058.npz") as pair,
        ):
            assert set(cached.files) == {"counts", "source"}
            np.testing.assert_array_equal(cached["counts"], pair["counts"])


if __name__ == "__main__":
    check()
