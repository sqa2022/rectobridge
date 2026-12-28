"""Probe the PHerc0139 TurnLinks windings at known fibre starts and endpoints."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from fork_bench import RESULTS, read_rows
from mates import table

DIGESTS = {
    "PHerc0139_windings_1.zip": "0f018a10cce1db49c3c55f07b933c3faff894e7e7f16ce9ee0873a5984fbf850",
    "PHerc0139_windings_2.zip": "3fd6653f5ca1ee30267688ce9ef793b195852cc522ed8fe578abeaf5426db336",
    "PHerc0139_best_windings_1.zip": "f14325c77973313439440c908f18431138cc041990f27d1576e432313be3041a",
    "PHerc0139_best_windings_2.zip": "bbb42cb5dbff39c0b8744b4fd3feacb9a5d5c14af41f82cf7b7bc3c9d67aec8a",
}


def windings(folder, best):
    for name, digest in DIGESTS.items():
        if ("_best_" in name) != best:
            continue
        path = folder / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
        with ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith("/meta.json"):
                    continue
                meta = json.loads(z.read(member))
                if "20260102150214" not in meta["source"] or meta["scale"] != [
                    0.0125,
                    0.0125,
                ]:
                    raise ValueError("Different CT scan or mesh step")
                data = []
                for axis in "xyz":
                    with Image.open(
                        io.BytesIO(z.read(member[:-9] + axis + ".tif"))
                    ) as image:
                        data.append(np.asarray(image))
                yield meta, np.stack(data, axis=-1)


def section(g, points):
    """Intersect complete bilinear cells at the query Z and project onto XY segments."""
    y, x = np.nonzero(g[..., 2] > 0)
    if not len(y):
        return np.full(len(points), np.inf)
    base = g[y[0], x[0], 2] - y[0] * 80
    if np.any(g[y, x, 2] != base + 80 * y):
        raise ValueError("Unsupported Z sampling")
    h = (points[:, 2] - base) / 80
    i = h.astype(int).clip(0, len(g) - 2)
    v = (h - i)[:, None, None]
    valid = (g[i, :, 2] > 0) & (g[i + 1, :, 2] > 0)
    line = (1 - v) * g[i, :, :2] + v * g[i + 1, :, :2]
    a = line[:, :-1]
    dx = line[:, 1:] - a
    delta = points[:, None, :2] - a
    length = (dx**2).sum(-1)
    t = ((delta * dx).sum(-1) / length.clip(1e-8)).clip(0, 1)
    dist2 = ((delta - t[..., None] * dx) ** 2).sum(-1)
    ok = valid[:, 1:] & valid[:, :-1] & (length <= 240**2)
    out = np.sqrt(np.where(ok, dist2, np.inf).min(1))
    return np.where((h >= 0) & (h <= len(g) - 1), out, np.inf)


def compare(folder, best):
    rows = [
        r for r in read_rows(RESULTS / "fork_marks.csv") if r["scroll"] == "PHerc0139"
    ]
    xyz = np.array([[[float(r[m + k]) for k in "xyz"] for m in "pab"] for r in rows])
    planes = {}
    for meta, g in windings(folder, best):
        planes[meta["winding"]] = section(g, xyz.reshape(-1, 3)).reshape(-1, 3)
    expected = 126 if best else 130
    if len(planes) != expected:
        raise ValueError("Incomplete windings")
    # Use the same winding for P and a candidate. A mark across the polar cut
    # may belong to an adjacent ID. Record cut crossings separately.
    numbers = meta["numbering"]
    if numbers["cut_deg"] != 0:
        raise ValueError("Expected a zero-degree cut")
    z, x, y = np.asarray(numbers["core_end"]).T
    theta = np.arctan2(
        xyz[:, :, 1] - np.interp(xyz[:, :, 2], z, y),
        xyz[:, :, 0] - np.interp(xyz[:, :, 2], z, x),
    ) % (2 * np.pi)
    crossed = np.rint((theta[:, :1] - theta[:, 1:]) / (2 * np.pi)).astype(int)
    idx = sorted(planes)
    d = np.array([planes[k] for k in idx])
    score = []
    for j in range(2):
        shift = crossed[:, j] * numbers["chirality"]
        edges = []
        for k in idx:
            b = planes[k][:, 1 + j]
            for s in [-1, 1]:
                b = np.where(
                    shift == s,
                    planes[k + s][:, 1 + j] if k + s in planes else np.inf,
                    b,
                )
            edges.append(b)
        score.append(np.hypot(d[:, :, 0], edges).min(0))
    for i, r in enumerate(rows):
        a, b = score[0][i], score[1][i]
        yield {
            "series": r["series"],
            "place": r["place"],
            "cut": int(np.any(crossed[i])),
            "a": a,
            "b": b,
            "vote": ("A" if a < b else "B") if a != b else "",
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--best", action="store_true")
    args = p.parse_args()
    table(args.out, list(compare(args.folder, args.best)))
