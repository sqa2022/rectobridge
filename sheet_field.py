"""Sparse, bit-packed access to a binary surface prediction in XYZ coordinates."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc

from radial import decode


def build(cache, keys, dest, scale):
    """Validate the supplied key list, keeping omitted Zarr blocks zero."""
    keys = sorted(keys)
    if not keys or len(set(keys)) != len(keys) or scale not in (1, 2, 4, 8):
        raise ValueError("Invalid keys or scale")
    if any(len(k) != 3 or min(k) < 0 or max(k) > 255 for k in keys):
        raise ValueError("Invalid ZYX key")
    dest.mkdir(parents=True, exist_ok=False)
    blosc.set_nthreads(1)
    with (dest / "field.bin").open("xb") as f:
        for key in keys:
            a = decode(cache / "_".join(map(str, key)))
            if a.max() > 1 and ((a != 0) & (a != 255)).any():
                raise ValueError("Not a binary mask")
            np.packbits(a, axis=2).tofile(f)
    (dest / "field.json").write_text(json.dumps({"scale": scale, "keys": keys}))


class Field:
    def __init__(self, folder, library):
        meta = json.loads((folder / "field.json").read_text())
        self.scale = meta["scale"]
        keys = np.asarray(meta["keys"], int)
        if (
            keys.ndim != 2
            or keys.shape[1] != 3
            or not 0 <= keys.min() <= keys.max() < 256
            or self.scale not in (1, 2, 4, 8)
        ):
            raise ValueError("Unexpected block coordinates")
        if len({tuple(k) for k in keys}) != len(keys):
            raise ValueError("Duplicate block")
        self.index = np.full(tuple(keys.max(0) + 1), -1, "i4")
        self.index[tuple(keys.T)] = np.arange(len(keys))
        self.data = np.memmap(folder / "field.bin", dtype="u1", mode="r").reshape(
            -1, 192, 192, 24
        )
        if len(self.data) != len(keys):
            raise ValueError("Unexpected block count")
        self.lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        p, i = ct.c_void_p, ct.c_int
        self.lib.profiles.argtypes = [p, p, i, i, i, i, i, p, p, i, i, i, p]
        self.lib.profiles.restype = i

    def sample(self, points, normals=None, half=0, step=1):
        q = np.ascontiguousarray(points, "f4")
        if normals is None:
            if half:
                raise ValueError("Missing directions")
            normals = q
        n = np.ascontiguousarray(normals, "f4")
        if (
            q.shape != n.shape
            or q.ndim < 2
            or q.shape[-1] != 3
            or not 0 <= half <= 64
            or q.size > 2**31 - 1
        ):
            raise ValueError("Invalid sample shape")
        out = np.empty((*q.shape[:-1], 2 * half + 1), "u1")
        ok = self.lib.profiles(
            self.data.ctypes.data,
            self.index.ctypes.data,
            *self.index.shape[::-1],
            len(self.data),
            self.scale,
            q.ctypes.data,
            n.ctypes.data,
            q.size // 3,
            half,
            step,
            out.ctypes.data,
        )
        if not ok:
            raise ValueError("Field dimensions or profile size out of range")
        return out


if __name__ == "__main__":
    import argparse

    from full_scan import REGIONS_USED, inputs

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "index", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--scale", type=int, choices=(2, 4), default=4)
    a = parser.parse_args()
    shape = REGIONS_USED["PHerc0139"] if a.scale == 4 else (10487, 3311, 3311)
    rows = inputs(a.cache, a.index, shape)
    build(
        a.cache,
        [(k, j, i) for k, group in rows.items() for _, j, i in group],
        a.output,
        a.scale,
    )
