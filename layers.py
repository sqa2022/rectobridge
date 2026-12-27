"""Build compact crossing examples from PHerc0139 t2 grids and the m7 mask."""

import argparse
from pathlib import Path

import numpy as np

from adjacent import features, probes
from crossings import depth
from ripple import Surface
from turn_test import reference
from windings import fetch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "crossings"
TRAIN = range(47, 56)
DEV = 56
TEST = (*range(23, 40), 57, 58)
ALL = (*TRAIN, DEV, *TEST)

SEGMENTS = {
    23: "20260311000000-w023_202603112281",
    24: "20260215000000-w024_2026021572",
    25: "20250108000000-w025_2025010863",
    26: "20250108000001-w026_2025010854",
    27: "20250108000002-w027_2025010845",
    28: "20250108000003-w028_2025010836",
    29: "20250108000004-w029_2025010827",
    30: "20250108000005-w030_2025010818",
    31: "20260130000000-w031_2026013019",
    32: "20260203000000-w032_2026020303",
    33: "20260219000000-w033_2026021913",
    34: "20260303000000-w034_2026030317",
    35: "20260317000000-w035_2026031718",
    36: "20260316000000-w036_2026031607",
    37: "20260310000000-w037_2026031015",
    38: "20260306000000-w038_2026030608",
    39: "20260302000000-w039_2026030210",
    40: "20250831000000-w040_2025083102",
    41: "20260108000000-w041_2026010816",
    42: "20260206000000-w042_2026020613",
    43: "20260112000000-w043_2026011217",
    44: "20260115000000-w044_2026011522",
    45: "20260126000000-w045_2026012619",
    46: "20260325000000-w046_20260325",
    47: "20260206000001-w047_2026020613",
    48: "20260219000001-w048_2026021912",
    49: "20260318000000-w049_20260318",
    50: "20260302000001-w050_2026030220",
    51: "20260306000001-w051_2026030600",
    52: "20260227000000-w052_2026022705",
    53: "20260220000000-w053_2026022021",
    54: "20260206000002-w054_2026020617",
    55: "20251226000000-w055_2025122611",
    56: "20260115000001-w056_2026011514",
    57: "20260127000000-w057_2026012713",
    58: "20260210000000-w058_2026021020",
    59: "20250223000000-w059_2025022312",
}


def download(root, i):
    name = SEGMENTS[i]
    src = f"PHerc0139/segments/{name}/mesh/{name[:14]}-on-20250728140407-9.362um-t2.tifxyz"
    dest = root / f"0139_w{i:03}"
    for item in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch((f"{src}/{item}", dest / item))
    return dest


def store(path, i, mask, profiles, truth):
    """Each channel counts active m7 voxels on nine parallel lines."""
    counts = np.rint(profiles * 9).astype("u1")
    np.testing.assert_array_equal(counts.astype("f4") / 9, profiles)
    assert len(counts) == len(truth) == mask.sum()
    path.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path / f"w{i:03}.npz", mask=mask, counts=counts, depth=truth.astype("f4")
    )


def load(path, i):
    with np.load(path / f"w{i:03}.npz") as data:
        return data["counts"].astype("f4") / 9, data["mask"], data["depth"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    parser.add_argument("--source", type=int, choices=ALL)
    args = parser.parse_args()
    m = Surface(args.cache)
    for i in [args.source] if args.source else ALL:
        download(args.refs, i)
        mask, p, n = probes(reference(args.refs, f"0139_w{i:03}"))
        profile = features(m, p, n)
        download(args.refs, i + 1)
        truth = depth(p, n, reference(args.refs, f"0139_w{i + 1:03}"))
        store(args.out, i, mask, profile, truth)
        print(i, len(p), np.isfinite(truth).sum(), flush=True)


if __name__ == "__main__":
    main()
