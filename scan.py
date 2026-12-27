"""Sparse reads of level-0 CT around a moving surface, in local xyz coordinates."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from field import bricks
from prepare import SIDE


class Local:
    """Use the same 128-voxel cache grid for Zarr and public volumes."""

    def __init__(self, path):
        import zarr

        self.array = zarr.open(str(path), mode="r")
        if not hasattr(self.array, "shape"):
            self.array = self.array["0"]
        if self.array.ndim != 3 or self.array.dtype != np.uint8:
            raise ValueError("Expected a level-0 uint8 z, y, x scan")
        self.end = np.array(self.array.shape[::-1])

    def read(self, key):
        return self.array[tuple(slice(i * SIDE, (i + 1) * SIDE) for i in key[::-1])]


class Window:
    """Populate only the bricks touched by the actual sampling stencils."""

    def __init__(self, source, lo, hi):
        self.source = source
        self.origin = np.maximum(0, np.floor(lo)).astype(int)
        stop = np.minimum(source.end, np.ceil(hi)).astype(int)
        self.size = stop - self.origin
        if np.any(self.size < 2) or np.prod(self.size, dtype=float) > 1200**3:
            raise ValueError("Empty or very large scan window. Use a smaller region.")
        self.image = np.zeros(tuple(self.size[::-1]), np.uint8)
        self.loaded = set()

    def require(self, low, high):
        """Cover inclusive per-point bounds in the local frame, including interpolation."""
        low, high = np.atleast_2d(low), np.atleast_2d(high)
        if (low < 0).any() or (high >= self.size).any() or (low > high).any():
            raise ValueError("Sampling would leave the available scan window")
        todo = sorted(bricks(low + self.origin, high + self.origin) - self.loaded)
        if todo:
            with ThreadPoolExecutor(6) as pool:
                for key, block in zip(
                    todo, pool.map(self.source.read, todo), strict=True
                ):
                    pos = np.array(key) * SIDE
                    a = np.maximum(pos, self.origin)
                    b = np.minimum(pos + SIDE, self.size + self.origin)
                    dst = tuple(
                        map(slice, (a - self.origin)[::-1], (b - self.origin)[::-1])
                    )
                    src = tuple(map(slice, (a - pos)[::-1], (b - pos)[::-1]))
                    self.image[dst] = block[src]
                    self.loaded.add(key)
        return self.image

    def crop(self, lo, hi):
        """Return an unpadded block. For rendering, hi is exclusive."""
        lo, hi = np.asarray(lo), np.asarray(hi)
        first, last = lo // SIDE, (hi - 1) // SIDE
        offsets = np.indices(tuple(last - first + 1)).reshape(3, -1).T
        low = np.maximum((first + offsets) * SIDE, lo)
        high = np.minimum((first + offsets + 1) * SIDE, hi) - 1
        data = self.require(low, high)
        return data[tuple(map(slice, lo[::-1], hi[::-1]))]

    def local(self, xyz):
        return (np.asarray(xyz) - self.origin).astype(np.float32)

    def world(self, xyz):
        return (xyz + self.origin).astype(np.float32)


class Tiles:
    """Bound memory for long extensions. Each CT stencil fits in its tile's halo."""

    def __init__(self, source, start):
        self.source = source
        self.origin = np.floor(start).astype(int)
        self.window = lru_cache(maxsize=12)(self._window)

    def _window(self, key):
        pos = np.asarray(key) * 256
        return Window(self.source, pos - 24, pos + 256 + 24)

    def groups(self, p):
        world = p + self.origin
        ids = np.floor(world / 256).astype(int)
        _, index, group = np.unique(ids, axis=0, return_index=True, return_inverse=True)
        for i, j in enumerate(index):
            rows = np.flatnonzero(group == i)
            win = self.window(tuple(ids[j]))
            yield rows, win, win.local(world[rows])
