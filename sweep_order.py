"""Assign a spiral index to each connected run without a starting surface."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from helix_graph import neighbours, offsets
from mates import table
from radial import sheets


def samples(items, stride=4):
    """Encode chart and within-chart turn separately at the angular seam."""
    n = len(items)
    rays = []
    for j, (g, _, p) in enumerate(items):
        y0, x0 = -p.row % stride, -p.column % stride
        y, x = np.nonzero(p.radius[y0::stride, x0::stride])
        y, x = y * stride + y0, x * stride + x0
        radius = p.radius[y, x]
        rev, angle = divmod(x + p.column, g.angles)
        site = (y + p.row) * g.angles + angle
        rays.append(
            (site.astype("i4"), radius.astype("i4"), (rev * n + j).astype("i4"))
        )
    return tuple(map(np.concatenate, zip(*rays, strict=True)))


def register(items, stride=4):
    site, radius, ids = samples(items, stride)
    n = len(items)
    a, b, count, close = neighbours(
        site, radius, ids.astype(np.int64), int(ids.max()) + 1
    )
    # Along an outgoing strip the coordinate increases by one after a wrap.
    i, u = divmod(a, n)
    j, v = divmod(b, n)
    keep = u != v
    u, v, i, j, count, close = (x[keep] for x in (u, v, i, j, count, close))
    t = offsets(n, u, v, 1 + i - j, 4 * count, close)
    edges = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    _, cc = connected_components(edges, directed=False)
    main = cc == np.bincount(cc[ids % n]).argmax()
    return np.where(main, t - t[main].min(), -1)


def run(folder):
    items = list(sheets(folder / "linked.zip", allow_strips=True))
    order = register(items)
    print(
        "assigned",
        int((order >= 0).sum()),
        len(order),
        "highest offset",
        int(order.max()),
        flush=True,
    )
    rows = []
    for i, ((grid, m, p), t) in enumerate(zip(items, order, strict=True)):
        rows.append(
            {
                "chart": i,
                "offset": int(t),
                "area": m["cm2"],
                "vertices": m["vertices"],
                "last": int(t + (p.column + p.radius.shape[1] - 1) // grid.angles)
                if t >= 0
                else -1,
            }
        )
    table(folder / "order.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
