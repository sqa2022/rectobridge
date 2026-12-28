"""Select distinct depths from a scan before reading any CT intensities."""

import argparse
from itertools import islice
from pathlib import Path

from atlas_sample import centre, choose, run
from radial import sheets


def schedule(candidates, first_z, count, spacing=512):
    """Farthest-first in Z, with support as the secondary criterion."""
    selected = [first_z]
    for _ in range(count):
        options = []
        for z, s, i, y, x in candidates:
            gap = min(abs(z - z0) for z0 in selected)
            if gap >= spacing:
                options.append((gap, round(s, 8), -i, z, y, x))
        if not options:
            break
        _, _, neg, z, y, x = max(options)
        selected.append(z)
        yield -neg, y, x


def locations(scan, count=4):
    if not 1 <= count <= 12:
        raise ValueError("Select between one and twelve new fields")
    _, row, _, grid, _, patch = choose(scan, None)
    first = grid.first_z + (patch.row + row) * grid.dz
    candidates = []
    for i, (g, _, p) in enumerate(
        islice(sheets(scan / "linked.zip", allow_strips=True), 100)
    ):
        s, y, x = centre(g, p)
        if s >= 0.55:
            candidates.append((g.first_z + (p.row + y) * g.dz, s, i, y, x))
    return list(schedule(candidates, first, count))


def sample(code, scan, cache, out, count, fetch):
    for i, point in enumerate(locations(scan, count), 1):
        run(code, scan, cache, out / str(i), fetch, point)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code")
    for key in ("scan", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--fetch", action="store_true")
    sample(**vars(p.parse_args()))
