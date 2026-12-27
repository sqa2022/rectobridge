"""Select a CT sampling offset on alternating sections, without moving the meshes."""

import argparse
from pathlib import Path

from radial_audit import write
from stitch_ct import SLICES, Raw, exposure
from stitch_data import BOUNDS, frame
from turn_test import reference


def choose(windings, raw, dest):
    rows = []
    for i in BOUNDS:
        if i == 45:
            continue
        _, n = frame(windings, i)
        q = reference(dest / "segments", f"RB{i:03}-sheet")
        for offset in range(-9, 10):
            g = q + offset * n
            length = weak = 0.0
            for z in SLICES[::2]:
                total, live, _, w, _ = exposure(raw, g, z)
                if abs(total - live) > 0.0001:
                    raise ValueError(f"Missing CT on {i} at {z}")
                weak += w
                length += total
            rows.append({"w": i, "offset": offset, "length": length, "weak70": weak})
        print(i, flush=True)
    write(dest / "stitch-calibration.csv", rows)

    def fraction(offset):
        samples = [r for r in rows if r["offset"] == offset]
        return sum(r["weak70"] for r in samples) / sum(r["length"] for r in samples)

    return min(range(-9, 10), key=fraction)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(
        "Recommended offset",
        choose(args.root / "windings", Raw(args.root / "slices"), args.out),
    )
