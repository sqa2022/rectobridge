"""Abstain when the two chart interiors disagree despite a convincing local overlap."""

import numpy as np

from radial_audit import Distances
from turn_chain import patch


def coverage(source, target, library, stride=1):
    """Share of the middle two thirds within one and two steps of target faces."""
    lo = source.ok.shape[1] // 6
    core = source.xyz[::stride, lo:-lo:stride]
    pts = core[np.isfinite(core).all(axis=2)]
    if len(pts) < 48:
        raise patch.JoinRejected("Sparse interior")
    step = source.step
    with Distances(library, pts, limit=2 * step + 0.01) as dist:
        dist.update(np.nan_to_num(target.xyz, nan=-1), 1)
        return [(dist.d2 <= (k * step) ** 2).mean() for k in (1, 2)]


def core_guard(vote, coverage):
    """Allow one direction to carry the evidence for a partial winding."""
    near, broad = np.max(coverage, axis=0)
    if near < 0.5:
        raise patch.JoinRejected("Median separation above one mesh step")
    if broad < 0.90 and vote < 0.98:
        raise patch.JoinRejected("Wide tail and inconsistent radial order")


def corroborate(a, b, vote, library, stride=1):
    stats = [coverage(a, b, library, stride), coverage(b, a, library, stride)]
    core_guard(vote, stats)
    return stats
