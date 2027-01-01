"""Rank possible continuations by the layers on either side of the torn sheet."""

from dataclasses import dataclass

import numpy as np

from tear import rank

TOLERANCE_MM = 0.04


@dataclass(frozen=True)
class Decision:
    review: int | None
    match: int | None
    scores: np.ndarray
    witnesses: np.ndarray


def order_vote(near, far):
    """Compare anonymous signed depths in mm at corresponding stations along a gap.

    Columns are cross sections. A row in far follows one sheet. The near
    columns can be sorted independently. Zero marks the departing surface.
    Missing intersections are NaN. The two stacks can have different heights.
    """
    near, far = (np.asarray(x, float) for x in (near, far))
    if (
        near.ndim != 2
        or far.ndim != 2
        or near.shape[1] != far.shape[1]
        or np.isinf(near).any()
        or np.isinf(far).any()
    ):
        raise ValueError("Expected two stacks with the same number of sections")

    here = np.isfinite(near).sum(0)
    there = np.isfinite(far).sum(0)
    # Broad, well populated sections are more informative than a pair
    # of isolated sheets. Counts may differ when a layer ends by the gap.
    weight = np.minimum(here, there).astype(float) ** 2 * np.exp(
        -0.65 * abs(here - there)
    )
    if weight.sum():
        weight /= weight.sum()
    score = np.zeros(len(far))
    witnesses = np.zeros(len(far), dtype=int)
    lo = (near < -TOLERANCE_MM).sum(0)
    hi = (near > TOLERANCE_MM).sum(0)
    bracketed = (np.minimum(lo, hi) >= 2) & (lo + hi + 1 == here)
    for j, depth in enumerate(far):
        below = (far < depth - TOLERANCE_MM).sum(0)
        above = (far > depth + TOLERANCE_MM).sum(0)
        present = np.isfinite(depth)
        cost = abs(below - lo) + abs(above - hi)
        score[j] = weight @ (present * np.exp(-0.5 * cost))
        # An automatic join requires two distinct neighbours on each side
        # and exactly one surface at the chosen depth on either bank.
        isolated = below + above + 1 == there
        witnesses[j] = np.count_nonzero(present & bracketed & isolated & (cost == 0))
    return score, witnesses


def decide(near, far, candidates, strength=None, distance_um=None):
    """Return positions in the shortlist. Background layers may also vote."""
    candidates = np.asarray(candidates)
    order, witnesses = order_vote(near, far)
    count = candidates.size
    if (
        candidates.ndim != 1
        or (count and candidates.dtype.kind not in "iu")
        or np.any(candidates < 0)
        or np.any(candidates >= len(order))
        or len(np.unique(candidates)) != count
    ):
        raise ValueError("Expected distinct far-bank row indices")
    ids = candidates.astype(np.intp)
    scores = 20 * order[ids]
    support = witnesses[ids]
    local = strong = None
    if strength is not None or distance_um is not None:
        fibre, distance = (np.asarray(x, float) for x in (strength, distance_um))
        if (
            fibre.shape != (count,)
            or distance.shape != (count,)
            or not np.isfinite(fibre).all()
            or not np.isfinite(distance).all()
            or np.any(distance < 0)
        ):
            raise ValueError("Expected one fibre strength and distance per candidate")
        scores += np.maximum(fibre, 0) - 2.5 * np.log(np.maximum(20, distance) / 180)
        local, strong = rank(fibre, distance)
    if count < 2:
        return Decision(None, None, scores, support)
    first, second = np.argsort(-scores)[:2].tolist()
    lead = scores[first] - scores[second]
    if lead <= 1e-9:
        return Decision(None, None, scores, support)
    review = Decision(first, None, scores, support)
    if local != first or np.shape(near)[1] < 6:
        return review

    # A layer outside the shortlist can veto the match. Require agreement
    # between the fibre/extension ranking and the complete stack.
    winner = ids[first]
    if order[winner] - np.max(np.delete(order, winner)) <= 0.1:
        return review
    if strong is None:
        # Weaker fibre matches need intact, bracketed cross sections.
        difference = np.isfinite(near).sum(0) - np.isfinite(far).sum(0)
        _, counts = np.unique(difference, return_counts=True)
        balanced = np.count_nonzero(difference == 0) == counts.max()
        enough = support[first] >= max(6, 0.1 * difference.size)
        if not balanced or not enough or fibre[first] < 1:
            return review
    return Decision(first, first, scores, support)
