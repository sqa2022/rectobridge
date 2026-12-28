"""Audit a continuous strip using its original TIFF addresses and seam maps."""

import numpy as np
from scipy.ndimage import label, map_coordinates

from turn_chain import patch


def source_error(xyz, owner, uv, grids):
    if xyz.shape != (*owner.shape, 3) or uv.shape != (*owner.shape, 2):
        raise ValueError("Inconsistent mesh and address shapes")
    if not np.array_equal(np.unique(owner[owner != 0]), np.arange(1, len(grids) + 1)):
        raise ValueError("Missing or unknown source grid")
    if not (xyz[owner == 0] == -1).all() or not np.isnan(uv[owner == 0]).all():
        raise ValueError("Expected empty addresses and coordinates at holes")
    error = 0.0
    for k, g in enumerate(grids, 1):
        if g.sense != (1, 1):
            raise ValueError("Use original TIFF orientation")
        used = owner == k
        rc = uv[used]
        if (
            not np.isfinite(rc).all()
            or (rc < 0).any()
            or (rc > np.array(g.ok.shape) - 1).any()
        ):
            raise ValueError("Source location outside input")
        integral = (rc == np.rint(rc)).all(axis=1)
        out = np.empty((len(rc), 3), "f")
        out[integral] = g.xyz[tuple(rc[integral].astype(int).T)]
        for axis in range(3):
            out[~integral, axis] = map_coordinates(
                g.xyz[..., axis], rc[~integral].T, order=1, cval=np.nan, prefilter=False
            )
        delta = np.linalg.norm(out - xyz[used], axis=1)
        if not np.isfinite(delta).all() or delta.max() > 0.003:
            raise ValueError("Source addresses do not reconstruct positions")
        error = max(error, float(delta.max()))
    return error


def audit(xyz, owner, uv, origins, links):
    """Recheck *both* endpoints after composing and cutting all seams."""
    keep = owner > 0
    faces = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]
    if label(faces)[1] != 1:
        raise ValueError("Disconnected surface")
    counts = [[] for _ in links]
    for di, dj in ((1, 0), (0, 1)):
        left = owner[: owner.shape[0] - di, : owner.shape[1] - dj]
        right = owner[di:, dj:]
        cross = (left != right) & (left != 0) & (right != 0)
        y, x = np.nonzero(cross)
        a, b = left[cross].astype(int), right[cross].astype(int)
        if (abs(a - b) != 1).any():
            raise ValueError("A seam skipped an input")
        for k in np.unique(np.minimum(a, b) - 1):
            use = np.minimum(a, b) == k + 1
            v = np.column_stack((y[use], x[use]))
            points = np.vstack((v, v + [di, dj]))
            old = owner[tuple(points.T)] == k + 1
            src = uv[tuple(points.T)]
            loc = points - origins[k + 1]
            q = links[k]
            if (
                (loc < 0).any()
                or (loc >= q.same.shape).any()
                or not q.same[tuple(loc.T)].all()
            ):
                raise ValueError("A crossing lost its measured support")
            if not np.array_equal(
                src[old], points[old] - origins[k]
            ) or not np.array_equal(src[~old], q.uv[tuple(loc[~old].T)]):
                raise ValueError("A second warp changed an earlier crossing")
            counts[k].append((v, v + [di, dj], bool(dj)))
    for group in counts:
        rows = np.unique(
            [int(y) for a, _, horizontal in group if horizontal for y in a[:, 0]]
        )
        if len(rows) < 16:
            raise patch.JoinRejected("Insufficient connected crossing rows")
        start = np.vstack([a for a, _, _ in group])
        stop = np.vstack([b for _, b, _ in group])
        yield len(rows), xyz[tuple(start.T)], xyz[tuple(stop.T)]
