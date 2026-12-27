"""Propose a neighbouring winding from one native PHerc0139 trace and m7."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, gaussian_filter1d

from front import angles
from march import unit
from repair import read_mesh, write_mesh
from ripple import Surface
from winding import SCALE


def probes(g):
    valid = g[..., 2] > 0
    active = binary_erosion(valid, iterations=2)
    normal = angles(g, valid).reshape(g.shape)
    active &= np.linalg.norm(normal, axis=2) > 0.99
    return active, g[active], normal[active]


def features(m, p, n, reach=45):
    z = np.arange(-19, reach + 1, dtype="f4")
    u = unit(np.cross(n, np.eye(3, dtype="f4")[np.argmin(np.abs(n), axis=1)]))
    v = np.cross(n, u)
    idx = np.argsort((p[:, 2] // 96) * 1e4 + (p[:, 0] // 128) * 100 + (p[:, 1] // 128))
    stencil = np.array(
        [[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4], [-4, -4], [4, -4], [4, 4], [-4, 4]],
        "f4",
    )
    out = np.zeros((len(p), len(z)), "f4")
    for start in range(0, len(p), 2048):
        take = idx[start : start + 2048]
        base = (
            p[take, None]
            + stencil[:, 0:1] * u[take, None]
            + stencil[:, 1:] * v[take, None]
        )
        q = base[:, :, None] + z[:, None] * n[take, None, None]
        out[take] = m.at(q).mean(axis=1)
    return out


def nearest(profile):
    """First resolved m7 maximum beyond the ridge at the source."""
    m = gaussian_filter1d(profile, 0.92, axis=1)
    first = (
        np.argmax(m[:, 14:25] * np.exp(-0.5 * ((np.arange(11) - 5) / 3.0) ** 2), axis=1)
        + 14
    )
    peak = (m[:, 1:-1] >= m[:, 2:]) & (m[:, 1:-1] > m[:, :-2]) & (m[:, 1:-1] > 0.21)
    idx = np.arange(1, 64)
    good = peak & ((idx - first[:, None]) >= 6) & (idx >= 23)
    return np.where(good.any(axis=1), np.argmax(good, axis=1) - 18, 13)


def field(mask, values):
    grid = np.zeros(mask.shape, dtype=values.dtype)
    grid[mask] = values
    return grid


def prioritise(mask, confidence):
    """Pool the ordering signal locally to retain connected patches."""
    local = gaussian_filter(field(mask, confidence), 1.25)
    weight = gaussian_filter(mask.astype("f4"), 1.25)
    return 0.75 * confidence + 0.25 * local[mask] / weight[mask]


def select(values, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("Keep a fraction in (0, 1]")
    count = int(np.ceil(len(values) * fraction))
    keep = np.zeros(len(values), bool)
    keep[np.argsort(-values, kind="stable")[:count]] = True
    return keep


def mesh(p, n, mask, dist, keep):
    q = np.full((*mask.shape, 3), -1, dtype="f4")
    q[mask] = p + n * dist[:, None]
    return clean(q, field(mask, keep))


def clean(q, ok):
    """Trim long edges and orphan vertices in a fresh candidate grid."""
    # Reject a vertex at a jump, so it cannot bridge the tear on another quad.
    bad = np.zeros_like(ok)
    for axis in [0, 1]:
        a = np.moveaxis(q, axis, 0)
        b = np.moveaxis(ok, axis, 0)
        cuts = (np.linalg.norm(np.diff(a, axis=0), axis=-1) > 41) & b[:-1] & b[1:]
        damage = np.moveaxis(bad, axis, 0)
        damage[1:] |= cuts
        damage[:-1] |= cuts
    ok &= ~bad
    full = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    used = np.zeros_like(ok)
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        used[i : i + len(full), j : j + full.shape[1]] |= full
    q[~used] = -1
    return q


def fingerprint(grid):
    return hashlib.sha256(grid.astype("<f4").tobytes()).hexdigest()


def signal(grid, p, n, cache, path=None, reach=45):
    """Cache only the nine-line sample counts, bound to this source geometry."""
    if path and path.exists():
        with np.load(path) as z:
            if str(z["source"]) != fingerprint(grid) or z["counts"].shape != (
                len(p),
                reach + 20,
            ):
                raise ValueError("Profile cache belongs to a different source")
            return z["counts"].astype("f4") / 9
    profile = features(Surface(cache), p, n, reach)
    if path:
        with path.open("xb") as out:
            np.savez_compressed(
                out, source=fingerprint(grid), counts=np.rint(profile * 9).astype("u1")
            )
    return profile


def propose(grid, model, cache=Path("m7"), profiles=None, fraction=0.5):
    from next_layer import predict

    mask, p, n = probes(grid)
    if not len(p):
        raise ValueError("No interior vertices on this source")
    a = signal(grid, p, n, cache, profiles)
    dist, confidence = predict(model, a, mask)
    score = prioritise(mask, confidence)
    chosen = select(score, fraction)
    return mesh(p, n, mask, dist, chosen), field(mask, score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    parser.add_argument(
        "--profiles",
        type=Path,
        help="Read or create an m7 profile cache for this source",
    )
    parser.add_argument(
        "--keep",
        type=float,
        default=0.5,
        help="Proportion retained before removing jumps and isolated vertices",
    )
    args = parser.parse_args()
    import tifffile
    import torch

    from next_layer import read_model

    torch.set_num_threads(min(4, torch.get_num_threads()))
    grid, meta = read_mesh(args.source, native=False)
    if not np.allclose(meta["scale"], SCALE, rtol=0.02):
        raise ValueError("Expected a native PHerc0139 t2 surface")
    q, score = propose(grid, read_model(), args.cache, args.profiles, args.keep)
    write_mesh(args.out, q, meta, scale=SCALE)
    tifffile.imwrite(args.out / "priority.tif", score, metadata=None)
    print("Vertices for review:", int((q[..., 2] > 0).sum()))


if __name__ == "__main__":
    main()
