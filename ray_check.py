"""Measure first intersections with reconstructions on the same ATLAS normal rays."""

import argparse
import hashlib
import io
import json
import lzma
import tarfile
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from mates import table
from prepare import index
from slab import sheets
from slab_score import references
from survey import ROOT

LINKS = {
    "PHerc0175A": "cd3d5af7bd324054fbe5a92d388e6a97c988973cd0147f0af304f3f7862bb5f3",
    "PHerc0175B": "1f002a0a278d5fc7234671e96fafe76af53a93058345ca58d5c4b952544de710",
    "PHerc0306B": "4b9a4ea4cdb87ea740f3b266cae77a21b1b846f2bfd77273feca0492cfe06275",
    "PHerc0483A": "5734644dfe326e78fa684447af0d6e791241649d30745d15c3ea2022c645274c",
    "PHerc0483B": "4abf6981eda20af374076fb248c1b8d8baf4e8de24c5fade2e1bd96adf245a7a",
    "PHerc0490A": "5b9653cec92d6e4e0b6dcd784a29ee9d22bbf2cb8160707a837196cb87119b10",
    "PHerc0846A": "156a6dbc30c3187206862aeb7cfd40786153f084ef2e6fbb5ca9e4f2f9b776fb",
    "PHerc0846B": "099c25c6bb76741c30197dadf84ac450122af58ee69d69352ecab2debf669fbf",
}


def windings(path):
    """Read the pinned First-pass Sheets tar.xz sequentially without extracting it."""
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != LINKS[path.name.split("-")[0]]
        ):
            raise ValueError("Unexpected First-pass release")
    planes = {}
    with lzma.open(path) as data, tarfile.open(mode="r|", fileobj=data) as tar:
        for member in tar:
            name = Path(member.name)
            if name.name not in ("x.tif", "y.tif", "z.tif"):
                continue
            if not member.isfile() or member.size > 64 * 1024**2:
                raise ValueError(name)
            r = planes.setdefault(name.parent, {})
            r[name.stem] = tifffile.imread(io.BytesIO(tar.extractfile(member).read()))
            if len(r) == 3:
                yield np.stack([r[a] for a in "xyz"], axis=-1)
                del planes[name.parent]
    if planes:
        raise ValueError("Partial winding")


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def triangles(p, n, a, b, c, cosine=0.85):
    """Signed line/triangle intersection. Default normal tolerance is 31.8 degrees."""
    e1, e2 = b - a, c - a
    normal = np.cross(e1, e2)
    det = dot(n, normal)
    use = (abs(det) >= cosine * np.linalg.norm(normal, axis=1)) & (abs(det) > 1e-8)
    idx = np.flatnonzero(use)
    delta = p[idx] - a[idx]
    t = -dot(delta, normal[idx]) / det[idx]
    cross = np.cross(n[idx], delta)
    u = dot(e2[idx], cross) / det[idx]
    v = -dot(e1[idx], cross) / det[idx]
    valid = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (abs(t) <= 6)
    return idx[valid], t[valid]


class Rays:
    """Prune by occupied spatial bins, then by a bounding sphere per quad."""

    def __init__(self, refs, *, cosine=0.85):
        if not 0 <= cosine <= 1:
            raise ValueError("Invalid minimum absolute normal cosine")
        self.cosine = cosine
        ids, points, normal = zip(*refs, strict=True)
        self.ids = ids
        self.stride = len(points[0])
        self.p = np.concatenate(points).astype(float)
        self.n = np.concatenate(normal).astype(float)
        self.n /= np.linalg.norm(self.n, axis=1)[:, None]
        if not np.isfinite(self.n).all():
            raise ValueError("Invalid reference normal")
        self.tree = cKDTree(self.p)
        self.low = self.p.min(0) - 56
        self.high = self.p.max(0) + 56
        self.active = np.zeros(
            tuple(((self.high - self.low) // 64 + 1).astype(int)), bool
        )
        self.active[tuple(((self.p - self.low) // 64).astype(int).T)] = True
        self.active = maximum_filter(self.active, 3, mode="constant")
        self.best = np.full(len(self.p), np.inf)
        self.single = np.zeros(len(ids), int)

    def select(self, g):
        ok = (g[..., 2] > 0) & np.isfinite(g).all(-1)
        full = ok[1:, 1:] & ok[1:, :-1] & ok[:-1, 1:] & ok[:-1, :-1]
        # Any hit on a quad of side <=45 is within 51 of its centre.
        center = (g[1:, 1:] + g[1:, :-1] + g[:-1, 1:] + g[:-1, :-1]) * 0.25
        y, x = np.nonzero(full & ((center >= self.low) & (center < self.high)).all(-1))
        pos = ((center[y, x] - self.low) // 64).astype(int)
        near = self.active[tuple(pos.T)]
        y, x = y[near], x[near]
        if not len(y):
            return np.empty((0, 4, 3))
        cells = np.stack(
            (g[y, x], g[y + 1, x], g[y + 1, x + 1], g[y, x + 1]), axis=1
        ).astype(float)
        edges = cells - np.roll(cells, 1, axis=1)
        return cells[(np.sum(edges**2, axis=2) <= 45**2).all(1)]

    def measure(self, g):
        cells = self.select(g)
        if not len(cells):
            return
        center = cells.mean(1)
        radius = np.sqrt(((cells - center[:, None]) ** 2).sum(-1).max(1)) + 6.00001
        hits = np.full(len(self.p), np.inf)
        # The shortest valid radius bin is used for each face.
        last = 0
        for bound in (14, 18, 23, 30, 40, 52):
            sub = np.flatnonzero((radius > last) & (radius <= bound))
            last = bound
            if not len(sub):
                continue
            D = cKDTree(center[sub]).sparse_distance_matrix(
                self.tree, bound, output_type="ndarray"
            )
            ix, pt = sub[D["i"]], D["j"]
            good = D["v"] <= radius[ix]
            ix, pt = ix[good], pt[good]
            for j in range(0, len(pt), 50000):
                k = pt[j : j + 50000]
                a, b, c, d = cells[ix[j : j + 50000]].transpose(1, 0, 2)
                for u, v, w in ((a, b, c), (a, c, d)):
                    m, t = triangles(self.p[k], self.n[k], u, v, w, self.cosine)
                    np.minimum.at(hits, k[m], abs(t))
        self.best = np.minimum(self.best, hits)
        self.single = np.maximum(
            self.single, (hits.reshape(-1, self.stride) <= 3).sum(1)
        )
        return hits

    def results(self):
        for name, v, one in zip(
            self.ids, self.best.reshape(-1, self.stride), self.single, strict=True
        ):
            yield {
                "id": name,
                "n": len(v),
                "at2": int((v <= 2).sum()),
                "at3": int((v <= 3).sum()),
                "at6": int((v <= 6).sum()),
                "single3": int(one),
            }


def run(folder, path, region, first):
    low = np.array(region["zyx"])[::-1] * 768
    refs = [
        (key, p + low, n) for key, p, n in references(folder, index(folder), region)
    ]
    rays = Rays(refs)
    if first:
        grids = windings(path)
    else:
        grids = (s.xyz(origin) for origin, _, s in sheets(path))
    for count, g in enumerate(grids, 1):
        rays.measure(g)
    out = list(rays.results())
    print(
        region["scroll"],
        path.name,
        count,
        len(out),
        *[
            round(sum(r[k] for r in out) / sum(r["n"] for r in out), 5)
            for k in ("at2", "at3", "at6", "single3")
        ],
        flush=True,
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["strips", "source", "output"]:
        cli.add_argument(name, type=Path)
    cli.add_argument("--first-pass", action="store_true")
    cli.add_argument("--scroll", nargs="+", choices=sorted(LINKS), default=list(LINKS))
    a = cli.parse_args()
    rows = []
    for region in json.loads((ROOT / "survey-boxes.json").read_bytes()):
        name = region["scroll"]
        if name not in a.scroll:
            continue
        path = a.source / (name + ("-windings.tar.xz" if a.first_pass else ".zip"))
        rows.extend(run(a.strips, path, region, a.first_pass))
    table(a.output, rows)
