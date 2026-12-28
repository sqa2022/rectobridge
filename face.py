"""Follow the inner writing face of a rolled sheet from its CT ridge."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import map_coordinates

from radial import area_cm2
from slab import STEP


def for_archive(sheet, pitch):
    """The compact slab format stores nonzero quarter-voxel depths."""
    rounded = np.maximum(0.25, np.rint(4 * sheet.depth) / 4)
    packed = replace(sheet, depth=np.where(sheet.depth > 0, rounded, 0))
    packed.area = area_cm2(packed.xyz((STEP, 0, 0)), pitch)
    return packed


def slope(depth, axis):
    """One-sided differences at the rim. Never differentiate across a hole."""
    lo = np.roll(depth, 1, axis)
    hi = np.roll(depth, -1, axis)
    lo.swapaxes(0, axis)[0] = 0
    hi.swapaxes(0, axis)[-1] = 0
    delta = np.where(hi > 0, hi, depth) - np.where(lo > 0, lo, depth)
    return delta / (STEP * (1 + ((lo > 0) & (hi > 0))))


def inner_face(sheet, volume, pitch, center_xy, *, fixed=False):
    """Shift each depth along its own chart ray. All coordinates are local.

    The radial vector selects the sign of the normal. A local intensity
    transition places the face. Do not change the footprint or fill holes.
    """
    center = np.asarray(center_xy, float)
    if center.shape != (2,) or not np.isfinite(center).all() or not 0 < pitch < 100:
        raise ValueError("Expected finite local center XY and voxel size in microns")
    depth = sheet.depth
    good = depth > 0
    xyz = sheet.xyz()[good].astype(float)
    if not len(xyz):
        return sheet
    axis = sheet.axis
    dx, dz = (slope(depth, a)[good] for a in (1, 0))
    radial = xyz[:, :2] - center
    dot = radial[:, axis] - dx * radial[:, 1 - axis]
    scale = np.sqrt(1 + dx**2 + dz**2)
    reliable = (np.abs(dot) > 0.35 * scale * np.linalg.norm(radial, axis=1)) & (
        scale < 2
    )
    # Moving by d along the normal requires d / cos(theta) along a chart ray.
    inward = -np.sign(dot) * scale
    expected = 20 / pitch
    offset = np.full(len(xyz), expected)
    if not fixed:
        offsets = np.linspace(-0.25, 2.25, 11) * expected
        query = np.repeat(xyz[:, None, :], len(offsets), axis=1)
        query[:, :, axis] += inward[:, None] * offsets
        profile = map_coordinates(
            volume,
            query.transpose(2, 0, 1)[::-1],
            order=1,
            mode="nearest",
            output=np.float32,
        )
        # The outward side is brighter. Locate the loss of CT signal with a
        # weak preference for a transition near the typical writing depth.
        response = profile[:, :-2] - profile[:, 2:]
        strength = response - 4 * ((offsets[1:-1] - expected) / expected) ** 2
        weight = np.exp((strength - strength.max(axis=1, keepdims=True)) / 8)
        estimate = (weight @ offsets[1:-1]) / weight.sum(axis=1)
        visible = (strength.max(axis=1) > 12) & (profile.min(axis=1) > 0)
        offset[visible] = estimate[visible] - 0.15 * expected
    pos = xyz[:, axis] + offset * inward
    use = reliable & (pos > 0) & (pos < volume.shape[2 - axis] - 1)
    result = depth.copy()
    result[good] = np.where(use, pos, xyz[:, axis])
    face = replace(sheet, depth=result)
    face.area = area_cm2(face.xyz((STEP, 0, 0)), pitch)
    return face
