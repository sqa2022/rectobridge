"""Image geometry shared by the published benchmark and local Zarr reader."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, zoom


@dataclass
class Section:
    xyz: np.ndarray  # sampling coordinates in voxels of this scale
    marks: np.ndarray  # display pixels, after upsampling
    origin: np.ndarray  # level-zero XYZ of P
    axes: np.ndarray  # level-zero XYZ per pixel in the display
    level: int

    def world(self, xy):
        return self.origin + (np.asarray(xy) - self.marks[0]) @ self.axes

    def bounds(self):
        lo = np.floor(self.xyz.min(axis=(0, 1, 2))).astype(int)
        hi = np.floor(self.xyz.max(axis=(0, 1, 2))).astype(int) + 2
        return lo, hi

    def sample(self, box, lo):
        """Trilinear interpolation, then halve in-plane spacing at level 2."""
        coords = (self.xyz - lo).transpose(3, 0, 1, 2)[::-1]
        v = map_coordinates(
            np.asarray(box, dtype="f4"), coords, order=1, mode="nearest"
        )
        if self.level == 2:
            h, w = v.shape[1:]
            v = zoom(v, (1, (2 * h - 1) / h, (2 * w - 1) / w), order=3)
        return v


def section(points, *, axial=False):
    """Make a 4.798 µm/pixel display from the 2.399 µm scan coordinate frame."""
    points = np.asarray(points, dtype="f8")
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError("Three finite XYZ positions required")
    scale = 2 if axial else 4
    p, a, b = points / scale
    x = (a + b) / 2 - p
    if not 12 <= np.linalg.norm(x) <= 1200 or np.linalg.norm(a - b) > 256:
        raise ValueError("Expected a local dispute with distinct start and finish")
    x /= np.linalg.norm(x)
    if axial:
        if not (a[2] == p[2] == b[2]) or p[2] % 1:
            raise ValueError("Axial marks must share one integer level-1 plane")
        y = np.array([-x[1], x[0], 0.0])
        border, width, planes = 18, 68, 3
    else:
        # The three marks fix the plane. Its normal can point in either direction.
        y = (a - b) - ((a - b) @ x) * x
        if np.linalg.norm(y) < 1e-6:
            raise ValueError("Three non-collinear points required")
        y /= np.linalg.norm(y)
        border, width, planes = 9, 28, 2
    z = np.cross(x, y)
    marks = np.array([[(q - p) @ x, (q - p) @ y] for q in (p, a, b)])
    width = max(width, int(np.ceil(abs(marks[1, 1]))) + (16 if axial else 8))
    stop = int(np.ceil(marks[1:, 0].max()))
    xyz = (
        p
        + np.arange(-border, stop + border + 1)[:, None] * x
        + np.arange(-width, width + 1)[:, None, None] * y
        + np.arange(-planes, planes + 1)[:, None, None, None] * z
    )
    return Section(
        xyz,
        (marks + [border, width]) * (scale // 2),
        points[0],
        np.stack([x, y]) * 2,
        1 if axial else 2,
    )


def read_local(array, plane):
    """Read a bounded ZYX cutout from a local NumPy or Zarr array."""
    lo, hi = plane.bounds()
    if len(array.shape) != 3 or (lo < 0).any() or (hi > array.shape[::-1]).any():
        raise ValueError("The requested section crosses the scan boundary")
    if np.prod(hi - lo) > 32 * 1024**2:
        raise ValueError("Cutout too large. Choose a closer start")
    return plane.sample(array[tuple(map(slice, lo[::-1], hi[::-1]))], lo)
