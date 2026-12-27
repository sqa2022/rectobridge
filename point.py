"""Trace a recto surface in a CT crop starting from a single point."""

import numpy as np
from scipy.ndimage import gaussian_filter

from march import STEP, grow, unit


def axes(scan, point):
    """Estimate a tangent plane from the local CT structure tensor."""
    centre = np.rint(point).astype(int)
    r = 20
    if hasattr(scan, "require"):
        scan = scan.require(centre - r, centre + r)
    z, y, x = centre[::-1]
    cube = scan[z - r : z + r + 1, y - r : y + r + 1, x - r : x + r + 1]
    if cube.shape != (2 * r + 1,) * 3:
        raise ValueError("Choose a seed at least 20 voxels from the crop boundary")
    q = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(q**2) / (8.0**2 * 2))
    kernel = g[:, None, None] * g[None, :, None] * g[None, None, :]
    gradient = np.stack(
        np.gradient(gaussian_filter(cube.astype(np.float32), 1.4))[::-1]
    )
    flat = gradient.reshape(3, -1)
    value, vec = np.linalg.eigh((flat * kernel.ravel()) @ flat.T)
    if value[-1] < 1e-3:
        raise ValueError("No CT contrast at this seed")
    n = vec[:, -1]
    if n[np.argmax(abs(n))] < 0:
        n = -n
    ref = np.array([1, 0, 0] if abs(n[2]) > 0.93 else [0, 0, 1], np.float32)
    u = unit(np.cross(ref, n))
    return u, np.cross(n, u)


def unfold(
    scan, point, radius, weights, method="model", spread=4, correction=0.5, swap=False
):
    if radius < STEP or radius % STEP:
        raise ValueError("Pick a positive radius divisible by four grid steps")
    point = np.asarray(point, np.float32)
    u, v = axes(scan, point)
    if swap:
        u, v = v, u
    t = np.arange(-4, 5, dtype=np.float32) * 2
    mesh = point + t[:, None] * u + t[:, None, None] * v
    for _ in range(4, radius, STEP):
        for _ in range(2):

            def extend(edge):
                return grow(scan, edge, STEP, weights, method, spread, correction)

            a = extend(mesh[:, ::-1])
            b = extend(mesh)
            mesh = np.concatenate([a[:, ::-1], mesh, b], 1).transpose(1, 0, 2)
    if swap:
        mesh = mesh.transpose(1, 0, 2)
    return mesh
