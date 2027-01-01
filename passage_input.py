"""Stream Sheetwalk and TurnLinks winding grids in a common physical frame."""

import io
import json
import re
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PARTS = {"meta.json", "x.tif", "y.tif", "z.tif"}


@dataclass
class Sheet:
    name: str
    xyz: np.ndarray
    pitch: float
    voxel: float
    meta: dict


def entries(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for m in z.infolist():
                if m.filename.split("/")[-1] in PARTS and 0 < m.file_size <= 64 << 20:
                    yield m.filename, z.read(m)
    else:
        with tarfile.open(path, mode="r|xz", bufsize=1 << 20) as archive:
            for m in archive:
                if (
                    m.isfile()
                    and not m.issparse()
                    and m.name.split("/")[-1] in PARTS
                    and 0 < m.size <= 64 << 20
                ):
                    with archive.extractfile(m) as f:
                        yield m.name, f.read()


def axis(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "F" or image.width * image.height > 16_777_216:
            raise ValueError("Expected a float32 coordinate map")
        return np.array(image, np.float32)


def decode(name, parts, unit):
    meta = json.loads(parts["meta.json"])
    x, y = meta["scale"]
    if x != y or not 0 < x <= 1:
        raise ValueError("Invalid mesh scale")
    if "scale_factor" in meta:
        voxel = unit / meta["scale_factor"]
    else:
        voxel = meta["voxel_size_um"] / 1000
        if abs(voxel - unit) > 0.00001:
            raise ValueError("Wrong scan resolution")
    pitch = voxel / x
    if not 0.01 <= pitch <= 1:
        raise ValueError("Unexpected grid step")
    p = np.stack([axis(parts[k + ".tif"]) for k in "xyz"], axis=-1)
    valid = (p > 0).all(axis=-1) & np.isfinite(p).all(axis=-1)
    p[~valid] = 0
    p *= voxel
    return Sheet(name, p, pitch, voxel, meta)


def sheets(paths, scan, unit):
    """The unit is the level-zero CT voxel size, in mm."""
    pending, seen = {}, set()
    origin = None
    for path in paths:
        for entry, data in entries(Path(path)):
            parts = entry.removeprefix("./").split("/")
            if (
                len(parts) != 4
                or parts[:2] != [scan, "windings"]
                or not re.fullmatch(r"w[+-]?[0-9]+", parts[2])
            ):
                continue
            name, key = parts[2:]
            row = pending.setdefault(name, {})
            if name in seen or key in row:
                raise ValueError(f"Duplicate {name}/{key}")
            row[key] = data
            if row.keys() == PARTS:
                s = decode(name, pending.pop(name), unit)
                tag = (s.meta.get("volume_uuid"), s.voxel, s.pitch)
                if origin is not None and tag != origin:
                    raise ValueError("Different scan frames")
                seen.add(name)
                origin = tag
                yield s
    if pending or not seen:
        raise ValueError("Missing or incomplete windings")


def faces(xyz, pitch):
    """Area of each complete quad in square mm, split along its main diagonal."""
    a, b = xyz[:-1, :-1], xyz[:-1, 1:]
    c, d = xyz[1:, :-1], xyz[1:, 1:]
    ok = (a[..., 2] > 0) & (b[..., 2] > 0) & (c[..., 2] > 0) & (d[..., 2] > 0)
    for edge in (b - a, c - a, d - b, d - c):
        ok &= np.einsum("...i,...i->...", edge, edge) <= (3 * pitch) ** 2
    diag = d - a
    u = np.cross(b - a, diag)
    v = np.cross(diag, c - a)
    ok &= np.einsum("...i,...i->...", u, v) > 0
    area = (np.linalg.norm(u, axis=-1) + np.linalg.norm(v, axis=-1)) / 2
    return np.where(ok, area, 0)
