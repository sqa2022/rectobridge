"""Compare full-width radial traces with four winding-scan v1 releases."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from bands import BANDS, REGIONS
from mates import table
from prepare import index
from radial import sheets
from ray_check import Rays
from slab_score import references

RELEASES = {
    "PHerc0175A_z5376-6912": "ec0bd3f232b1969d568e3dee0a695061a027e6c5b745769af3cc20ade2968147",
    "PHerc0175A_z6912-8448": "529284041ed7a19d18fbc5e00039e89eaa254d4cbff3bdf20941993b1e2e9386",
    "PHerc0175A_z8448-9984": "1256b7df6a73fdd08f8e307dd0bfbd5c1b571bd3e710f8b32af761f51b0b63b8",
    "PHerc0800_z5376-6912": "6d8d33edccd669bf6b0c5ed6eb50e02ff4959e4c03e85b2c8834dc452ccc5a69",
}


def public_grids(folder, band):
    path = folder / (band + "_windings.zip")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RELEASES[band]:
            raise ValueError("Unexpected winding-scan release")
    scroll, z = BANDS[band]
    with ZipFile(path) as pack:
        meta = json.loads(pack.read(band + "/band.json"))
        if (
            meta["scroll"] != scroll
            or meta["scan"] != REGIONS[scroll]["scan"]
            or meta["z"] != [z * 768, (z + 2) * 768]
            or len(meta["windings"]) != 91
        ):
            raise ValueError("Unexpected winding set")
        for key in meta["windings"]:
            yield np.stack(
                [
                    tifffile.imread(io.BytesIO(pack.read(f"{band}/{key}/{axis}.tif")))
                    for axis in "xyz"
                ],
                -1,
            )


def panel(folder, band):
    scroll, z = BANDS[band]
    region = dict(REGIONS[scroll], zyx=[z, 0, 0], blocks=[2, 13, 13])
    return sorted(
        [
            (i, p + [0, 0, z * 768], n)
            for i, p, n in references(folder, index(folder), region)
        ],
        key=lambda t: t[0],
    )


def compare(left, right, band):
    if left.ids != right.ids or left.stride != right.stride:
        raise ValueError("Mismatched reference grids")
    face = left.best.reshape(-1, left.stride)
    traced = right.best.reshape(-1, left.stride)
    for i, (a, b) in enumerate(zip(face, traced, strict=True)):
        common = (a <= 6) & (b <= 6)
        yield {
            "band": band,
            "strip": i,
            "n": len(a),
            "peer3": int((a <= 3).sum()),
            "radial3": int((b <= 3).sum()),
            "peer_one": int(left.single[i]),
            "radial_one": int(right.single[i]),
            "peer6": int((a <= 6).sum()),
            "radial6": int((b <= 6).sum()),
            "common6": int(common.sum()),
            "peer_common3": int((a[common] <= 3).sum()),
            "radial_common3": int((b[common] <= 3).sum()),
            "closer": int((b[common] < a[common]).sum()),
            "farther": int((b[common] > a[common]).sum()),
        }


def score(strips, release, outputs, band, *, suffix="-rad", strict=False):
    refs = panel(strips, band)
    cosine = np.cos(np.deg2rad(15)) if strict else 0.85
    first = Rays(refs, cosine=cosine)
    for xyz in public_grids(release, band):
        first.measure(xyz)
    second = Rays(refs, cosine=cosine)
    for grid, _, sheet in sheets(outputs / (band + suffix + ".zip"), allow_strips=True):
        second.measure(sheet.xyz(grid))
    return list(compare(first, second, band))


def totals(rows):
    return dict(
        band=rows[0]["band"],
        strips=len(rows),
        **{k: sum(r[k] for r in rows) for k in rows[0] if k not in {"strip", "band"}},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("strips", "release", "outputs", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--linked", action="store_true")
    cli.add_argument(
        "--strict", action="store_true", help="Require normals within 15 degrees"
    )
    cli.add_argument("--band", nargs="+", choices=BANDS, default=list(BANDS))
    a = cli.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    results = []
    samples = []
    for key in a.band:
        rows = score(
            a.strips,
            a.release,
            a.outputs,
            key,
            suffix="-linked" if a.linked else "-rad",
            strict=a.strict,
        )
        samples.extend(rows)
        results.append(totals(rows))
        print(results[-1], flush=True)
    table(a.dest / "band-score.csv", results)
    table(a.dest / "band-strips.csv", samples)
