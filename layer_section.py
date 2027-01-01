"""Measure independent banks of a tear in physical coordinates (millimetres)."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


@dataclass(frozen=True)
class Front:
    start: np.ndarray
    direction: np.ndarray
    normal: np.ndarray
    length: float
    inset: float

    def bank(self, surfaces, far):
        """Measure whichever surfaces are available on this bank."""
        p, d = self.start, self.direction
        query = p + self.length * d if far else p
        rows = [
            surface.intersect(query, self.normal, d if far else -d, self.inset)
            for surface in surfaces
        ]
        return np.asarray(rows).reshape((len(rows), len(p)))


class Layer:
    """A sampled TIFXYZ surface with node pitch in mm. Missing nodes are negative."""

    def __init__(self, xyz_mm, pitch):
        self.xyz = np.asarray(xyz_mm)
        if (
            self.xyz.ndim != 3
            or self.xyz.shape[-1] != 3
            or not np.isfinite(pitch)
            or pitch <= 0
        ):
            raise ValueError("Expected an H by W by 3 surface and a positive pitch")
        self.pitch = pitch
        thin = max(1, round(0.16 / pitch))
        points = self.xyz[::thin, ::thin].reshape(-1, 3)
        valid = (points > 0).all(-1) & np.isfinite(points).all(-1)
        self.tree = cKDTree(points[valid])

    def intersect(self, query, normal, outward, inset):
        """Intersect local tangent planes with rays through the tear front.

        Fit each plane on its own bank. Three iterations move the fit from
        the extrapolated point to the intersection. Reject grazing rays.
        """
        if self.tree.n < 12 or not len(query):
            return np.full(len(query), np.nan)
        edge = query - inset * outward
        p = query
        for _ in range(3):
            _, ids = self.tree.query(p, k=12)
            points = self.tree.data[ids]
            use = dot(points - edge[:, None], outward[:, None]) >= 0
            count = use.sum(1)
            center = (points * use[..., None]).sum(1) / np.maximum(count[:, None], 1)
            centered = (points - center[:, None]) * use[..., None]
            eig, vec = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
            n = vec[:, :, 0]
            n *= np.where(dot(n, normal) < 0, -1.0, 1.0)[:, None]
            scale = dot(n, normal)
            depth = dot(center - query, n) / np.maximum(scale, 0.15)
            p = query + depth.clip(-5, 5)[:, None] * normal
        ok = (
            (count >= 5)
            & (eig[:, 1] > 0.005)
            & (scale > 0.35)
            & (np.linalg.norm(p - center, axis=-1) < 0.36)
            & (abs(depth) < 5)
        )
        return np.where(ok, depth, np.nan)

    def front(self, side, edge, centre, width, gap, *, inset=0.4, span=1.2, step=0.4):
        """Lay rays every 0.4 mm using only the incoming side of the break."""
        if side not in ("below", "right", "above", "left"):
            raise ValueError("Unknown direction")
        if (
            not np.isfinite([edge, centre, width, gap, inset, span, step]).all()
            or min(width, gap, inset, span, step) <= 0
        ):
            raise ValueError("Expected finite coordinates and positive dimensions")
        surface = (
            self.xyz if side in ("below", "above") else self.xyz.transpose(1, 0, 2)
        )
        if side in ("above", "left"):
            surface = surface[::-1]
            edge = (len(surface) - 1) * self.pitch - edge
        k = int(width / step / 2)
        offsets = np.arange(-k, k + 1) * step
        r = np.rint((edge - inset - np.array([0.0, span])) / self.pitch).astype(int)
        if min(r) < 0 or max(r) >= len(surface) or r[0] == r[1]:
            raise ValueError("Not enough incoming surface for the tangent")
        c = np.rint((centre + offsets) / self.pitch).astype(int)
        h = max(1, round(0.4 / self.pitch))
        c = np.unique(c[(c >= h) & (c < surface.shape[1] - h)])
        q = surface[r[:, None, None], c[:, None] + np.arange(-h, h + 1)]
        valid = ((q > 0) & np.isfinite(q)).all(axis=(0, 2, 3))
        q = q[:, valid]
        p = q.mean(2, dtype=float)
        d = unit(p[0] - p[1])
        tangent = unit((q[:, :, -1] - q[:, :, 0]).mean(0))
        normal = unit(np.cross(d, tangent))
        use = dot(normal, normal) > 0.99
        length = edge - r[0] * self.pitch + gap + inset
        return Front(p[0, use], d[use], normal[use], length, inset)
