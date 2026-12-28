"""Build a portable inspection desk for the PHerc0139 height cuts."""

import argparse
import base64
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from height import GRID, SHAPE, STEP, brick, manifest
from height_join import STRIDE
from radial import sheets


def plane(cache, blocks, z):
    """Read the M7 plane halfway between two adjacent chart rows."""
    layer, local = divmod(z, STEP)
    image = np.zeros(SHAPE[1:], "u1")
    for key, info in blocks.items():
        if key[0] != layer:
            continue
        _, y, x = key
        dest = image[STEP * y : STEP * (y + 1), STEP * x : STEP * (x + 1)]
        values = brick(cache, key, info, False)
        dest[:] = values[local, : dest.shape[0], : dest.shape[1]]
    return np.packbits(image, axis=1)


def edges(p):
    for cut in range((p.row // STRIDE + 1) * STRIDE, p.row + len(p.radius), STRIDE):
        j = cut - p.row
        a, b = p.radius[j - 1 : j + 1]
        live = (a > 0) & (b > 0)
        x = np.flatnonzero(live[:-1] & live[1:])
        if len(x):
            yield cut, np.column_stack((x + p.column, a[x], a[x + 1], b[x], b[x + 1]))


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def book(archive, cache, out):
    by_cut = defaultdict(list)
    sources = []
    for i, (grid, row, patch) in enumerate(sheets(archive)):
        if grid != GRID or i >= 65536:
            raise ValueError("Expected PHerc0139 height charts")
        sources.append(round(row["cm2"], 4))
        for cut, v in edges(patch):
            by_cut[cut].append(np.column_stack((np.full(len(v), i), v)))
    if not by_cut:
        raise ValueError("No joined cuts")
    blocks = manifest()
    scans = []
    for cut in sorted(by_cut):
        z = cut * GRID.dz - 4
        img = plane(cache, blocks, z // 4)
        data = np.vstack(by_cut.pop(cut)).astype("<u2")
        scans.append({"z": z, "image": encode(img), "quads": encode(data)})
        print(z, len(data), flush=True)
    template = Path(__file__).with_name("height_book.html").read_text(encoding="utf-8")
    payload = json.dumps({"scans": scans, "cm2": sources}, separators=(",", ":"))
    with out.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*HEIGHT_DATA*/", payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cache", "output"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    book(a.archive, a.cache / "PHerc0139", a.output)
