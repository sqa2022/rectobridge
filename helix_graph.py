"""Estimate integer turns from local radial order and along-sheet contacts."""

import numpy as np
from ortools.graph.python import min_cost_flow
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from roll import agreement, matches, rims


def offsets(n, u, v, delta, under, over):
    """Minimise asymmetric absolute error on t[v] - t[u] relative to delta.

    The dual sends a circulation f in [-over, under] to maximise delta @ f.
    Shift f by over to give each arc a zero lower bound. Residual arcs then
    encode inequalities on t. Pick the least non-negative solution.
    """
    u, v, delta, under, over = (
        np.asarray(x, dtype=np.int64) for x in (u, v, delta, under, over)
    )
    if not (len(u) == len(v) == len(delta) == len(under) == len(over)) or not len(u):
        raise ValueError("Expected nonempty parallel constraint arrays")
    if (
        min(u.min(), v.min()) < 0
        or max(u.max(), v.max()) >= n
        or min(under.min(), over.min()) < 0
    ):
        raise ValueError("Bad node or negative penalty")
    flow = min_cost_flow.SimpleMinCostFlow()
    capacity = under + over
    arcs = flow.add_arcs_with_capacity_and_unit_cost(u, v, capacity, -delta)
    supply = np.zeros(n, np.int64)
    np.add.at(supply, u, over)
    np.subtract.at(supply, v, over)
    flow.set_nodes_supplies(np.arange(n), supply)
    if flow.solve() != flow.OPTIMAL:
        raise ValueError("No optimal turn assignment")
    sent = flow.flows(arcs)
    fwd, rev = sent < capacity, sent > 0
    src = np.r_[u[fwd], v[rev]]
    dst = np.r_[v[fwd], u[rev]]
    gain = np.r_[delta[fwd], -delta[rev]]
    turn = np.zeros(n, np.int64)
    for _ in range(n):
        bound = turn[src] + gain
        change = bound > turn[dst]
        if not change.any():
            break
        np.maximum.at(turn, dst[change], bound[change])
    else:
        raise ValueError("Inconsistent residual graph")
    diff = turn[v] - turn[u] - delta
    cost = np.maximum(-under * diff, over * diff).sum()
    if cost != -flow.optimal_cost() - delta @ over:
        raise ValueError("Turn costs disagree with flow certificate")
    return turn


def contacts(patch, tiles, side):
    """Weight a tile boundary by the number of intact edges across it."""
    for axis, start, other in (
        (0, patch.row, patch.column),
        (1, patch.column, patch.row),
    ):
        r = patch.radius.swapaxes(0, axis)
        nodes = tiles.swapaxes(0, axis)
        for row in range(side - start % side, len(r), side):
            across = np.flatnonzero((r[row] > 0) & (r[row - 1] > 0)) + other
            cols, counts = np.unique(across // side, return_counts=True)
            i = (start + row) // side
            for j, count in zip(cols, counts, strict=True):
                yield nodes[i - 1, j], nodes[i, j], 0, count


def samples(patch, tiles, angles, side, stride):
    y0, x0 = -patch.row % stride, -patch.column % stride
    y, x = np.nonzero(patch.radius[y0::stride, x0::stride])
    y, x = y0 + y * stride, x0 + x * stride
    radius = patch.radius[y, x].astype(np.int32)
    y += patch.row
    x += patch.column
    return y * angles + x, radius, tiles[y // side, x // side]


def neighbours(site, radius, node, n):
    """Adjacent samples on each ray vote for an outward step.

    A long gap can hide several layers. It supplies only a lower bound.
    Radii in the archive are in eighths of a voxel.
    """
    order = np.lexsort((radius, site))
    r = np.diff(radius[order])
    mask = (np.diff(site[order]) == 0) & (r >= 7 * 8) & (r < 100 * 8)
    ids = node[order]
    pair = ids[:-1][mask] * n + ids[1:][mask]
    keys, group, count = np.unique(pair, return_inverse=True, return_counts=True)
    close = np.bincount(group, weights=(r[mask] < 28 * 8)).astype(np.int64)
    keep = count >= 3
    u, v = divmod(keys[keep], n)
    return u, v, count[keep], close[keep]


def assign(items, side=24, stride=4, penalty=4):
    """Return the turn of each sampled tile. -1 marks unregistered tiles."""
    angles = items[0][0].angles
    if min(side, stride, penalty) < 1 or angles % side or side % stride:
        raise ValueError(
            "Tiles must divide the angular sweep and align with the stride"
        )
    height = max(p.row + len(p.radius) for _, _, p in items)
    shape = (len(items), (height + side - 1) // side, angles // side)
    tiles = np.arange(np.prod(shape)).reshape(shape)
    ties = []
    rays = []
    for ids, (_, _, p) in zip(tiles, items, strict=True):
        rays.append(samples(p, ids, angles, side, stride))
        ties.extend(contacts(p, ids, side))
    for a, b, _ in matches(*rims(items, 0)):
        rows = np.flatnonzero(agreement(a.profile, b.profile))
        keys, counts = np.unique(rows // side, return_counts=True)
        for j, count in zip(keys, counts, strict=True):
            ties.append((tiles[a.key, j, -1], tiles[b.key, j, 0], 1, count))
    site, radius, keys = map(np.concatenate, zip(*rays, strict=True))
    active, node = np.unique(keys, return_inverse=True)
    n = len(active)
    remap = np.full(tiles.size, -1, np.int64)
    remap[active] = np.arange(n)
    src, dst, count, close = neighbours(site, radius, node, n)
    u, v, shift, weight = np.asarray(ties, dtype=np.int64).reshape(-1, 4).T
    u, v = remap[u], remap[v]
    ok = (u >= 0) & (v >= 0)
    weight = 3 * weight[ok]
    u, v = np.r_[src, u[ok]], np.r_[dst, v[ok]]
    delta = np.r_[np.ones_like(src), shift[ok]]
    t = offsets(n, u, v, delta, np.r_[penalty * count, weight], np.r_[close, weight])
    # Disconnected pieces can slide by an arbitrary number of turns.
    edges = coo_matrix((np.ones_like(u), (u, v)), shape=(n, n))
    _, group = connected_components(edges, directed=False)
    main = group == np.bincount(group[node]).argmax()
    result = np.full(tiles.size, -1, np.int32)
    result[active[main]] = t[main] - t[main].min()
    return result.reshape(shape)
