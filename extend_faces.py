"""Grow a connected inclined patch using overlapping faces from its neighbours."""

import argparse
import ctypes
from pathlib import Path

import numpy as np
from mates import table
from radial import connected
from scipy.spatial import cKDTree


def frame(g):
    """Recover the two exact eight-voxel axes of an inclined chart."""
    if g.ndim != 3 or g.shape[2] != 3:
        raise ValueError("Expected height, width and XYZ")
    i, j = np.nonzero(g[..., 2] > 0)
    if len(i) < 4 or not np.isfinite(g).all():
        raise ValueError("Expected a finite inclined grid with complete faces")
    a = np.column_stack([j, i]).astype("d")
    a -= a.mean(0)
    p = g[i, j].astype("d")
    c = p.mean(0)
    u = np.linalg.lstsq(a, p - c, rcond=None)[0]
    # Curvature leaves a rank-one residual along the original depth axis.
    r = p - c - a @ u
    w, q = np.linalg.eigh(r.T @ r)
    if w[-1] < 1e-5:
        n = np.cross(*u)
        n /= max(np.linalg.norm(n), 1e-10)
    else:
        n = q[:, -1]
    if n @ np.cross(*u) < 0:
        n = -n
    m = np.vstack([(u - (u @ n)[:, None] * n) / 8, n])
    origin = c - 8 * np.array([j.mean(), i.mean()]) @ m[:2]
    if not np.allclose(m @ m.T, np.eye(3), atol=1e-4) or w[1] > 1.0e-3:
        raise ValueError("Input must be an eight-voxel incline grid")
    return m, origin


def candidates(grids, axes):
    pts = []
    group = []
    for k, g in enumerate(grids):
        s = g[::3, ::3]
        s = s[s[..., 2] > 0]
        pts.append(s)
        group.extend([k] * len(s))
    tree = cKDTree(np.concatenate(pts))
    pairs = tree.query_pairs(15, output_type="ndarray")
    ij = np.array(group, dtype=int)[pairs]
    ij.sort(axis=1)
    x, y = ij.T
    good = (x != y) & (abs((axes[x, 2] * axes[y, 2]).sum(1)) > 0.76)
    u, cnt = np.unique(x[good] * len(grids) + y[good], return_counts=True)
    return np.column_stack(divmod(u[cnt >= 7], len(grids)))


class Projector:
    def __init__(self, path):
        self.call = ctypes.CDLL(str(Path(path).resolve())).project_faces
        arr = np.ctypeslib.ndpointer(dtype="f", flags="C_CONTIGUOUS")
        self.call.argtypes = (
            arr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            arr,
        )
        self.call.restype = None

    def __call__(self, g, h, w, m, o, pad):
        if g.ndim != 3 or g.shape[2] != 3 or not np.isfinite(g).all():
            raise ValueError("Expected finite XYZ triples")
        r = (g - o) @ (m.T / [8, 8, 1]) + [pad, pad, 0]
        r[g[..., 2] <= 0] = np.nan
        t = np.ascontiguousarray(r, dtype="f")
        if np.any(np.abs(t) > 2550):
            raise ValueError("Nonlocal donor")
        q = np.full((h + pad * 2, w + pad * 2), np.nan, "f")
        self.call(t, *t.shape[:2], *q.shape, q)
        q[np.isinf(q)] = np.nan
        return q


def agrees(diff):
    return (
        len(diff) >= 50
        and (diff > 1.5).mean() <= 0.5
        and (diff > 3.5).mean() <= 0.1
        and (diff > 6).mean() <= 0.01
    )


def grow(g, m, o, others, project, pad=28):
    """Sample triangles on the original axes. Do not move any base vertex."""
    h, w = g.shape[:2]
    src = (slice(pad, pad + h), slice(pad, pad + w))
    base = ((g - o) @ m[2]).astype("f")
    base[g[..., 2] <= 0] = np.nan
    d = np.pad(base, pad, constant_values=np.nan)
    keep = np.isfinite(d)
    sums = np.zeros_like(d)
    votes = np.zeros(d.shape, "i4")
    lo = np.full_like(d, np.inf)
    hi = -lo
    used = 0
    for other in others:
        cand = project(other, h, w, m, o, pad)
        ok = np.isfinite(cand)
        common = keep & ok
        if not agrees(np.abs(cand[common] - d[common])):
            continue
        used += 1
        sums[ok] += cand[ok]
        votes[ok] += 1
        lo = np.fmin(lo, cand)
        hi = np.fmax(hi, cand)
    if not used:
        return g, 0, 0
    add = (votes >= 1) & ~keep & (hi - lo <= 4)
    d[add] = sums[add] / votes[add]
    # Remove both new ends at a jump, even if the other end is another donor.
    bad = np.zeros_like(add)
    for k in (0, 1):
        v = np.rollaxis(d, k)
        jump = abs(v[1:] - v[:-1]) > 8
        bb = np.rollaxis(bad, k)
        bb[1:] |= jump
        bb[:-1] |= jump
    d[add & bad] = np.nan
    for i, j, t in connected(d + 512):
        if i > pad or j > pad or t.shape[0] + i < h + pad or t.shape[1] + j < w + pad:
            continue
        use = t > 0
        inner = slice(pad - i, pad - i + h), slice(pad - j, pad - j + w)
        if not np.all(use[inner][keep[src]]):
            continue
        more = use.sum() - keep.sum()
        if more < 16:
            continue
        r, c = np.indices(t.shape)
        coords = np.stack([(c + j - pad) * 8, (r + i - pad) * 8, t - 512], -1) @ m + o
        coords[~use] = -1
        coords[inner][keep[src]] = g[keep[src]]
        return coords.astype("f"), used, int(more)
    return g, 0, 0


def assemble(grids, project):
    axes, origins = map(np.stack, zip(*map(frame, grids), strict=True))
    donors = [[] for _ in grids]
    for a, b in candidates(grids, axes):
        donors[a].append(grids[b])
        donors[b].append(grids[a])
    for i, g in enumerate(grids):
        mesh, used, more = grow(g, axes[i], origins[i], donors[i], project)
        yield (
            mesh,
            {
                "index": i,
                "neighbours": len(donors[i]),
                "agreed": used,
                "initial": int((g[..., 2] > 0).sum()),
                "added": more,
            },
        )


def example(folder, scroll, grids, records):
    """Export the largest extension, by added nodes, and read it back."""
    from incline import export
    from repair import read_mesh

    best = max(records, key=lambda r: r["added"])
    if best["added"] == 0:
        raise ValueError("No patch was extended")
    key = list(grids)[best["index"]]
    mesh = grids[key]
    export(folder, mesh, scroll, grown=True)
    saved, _ = read_mesh(folder, native=False)
    if not np.array_equal(saved, mesh):
        raise ValueError("TIFXYZ round trip differs")
    return best["index"]


def run(source, out, log, library, sample=None, scroll=None):
    if out.exists() or log.exists():
        raise FileExistsError("Supply fresh output paths")
    with np.load(source, allow_pickle=False) as f:
        grids = dict(f)
    if not grids:
        raise ValueError("Empty block")
    output = {}
    records = []
    for key, (mesh, row) in zip(
        grids, assemble(list(grids.values()), Projector(library)), strict=True
    ):
        output[key] = mesh
        records.append(row)
    with out.open("xb") as stream:
        np.savez_compressed(stream, **output)
    table(log, records)
    if sample is not None:
        print("Exported index", example(sample, scroll, output, records))
    print(
        len(records),
        sum(r["added"] > 0 for r in records),
        sum(r["initial"] for r in records),
        sum(r["added"] for r in records),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "out", "log", "library"):
        p.add_argument(field, type=Path)
    p.add_argument("--sample", type=Path)
    p.add_argument("--scroll", choices=["PHerc0175A", "PHerc0800"])
    args = p.parse_args()
    if bool(args.sample) != bool(args.scroll):
        p.error("Supply --sample and --scroll together")
    run(args.source, args.out, args.log, args.library, args.sample, args.scroll)
