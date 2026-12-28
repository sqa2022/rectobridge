"""Unwrap multi-sheet boxes in two directions, with no scroll centre or seed."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.ndimage import convolve

from radial import Grid, area_cm2, connected, credit, regularize
from repair import write_mesh

STEP = 8


@dataclass
class Sheet:
    """Rows advance along Z. Columns advance along Y (axis 0) or X (axis 1)."""

    axis: int
    row: int
    column: int
    depth: np.ndarray
    area: float

    def coords(self):
        y, x = np.nonzero(self.depth)
        return y + self.row, x + self.column, self.depth[y, x]

    def xyz(self, origin=(0, 0, 0)):
        start = np.array(origin, dtype="f")
        y, x = np.indices(self.depth.shape, dtype="f")
        xyz = np.empty((*x.shape, 3), "f")
        xyz[..., self.axis] = self.depth
        xyz[..., 1 - self.axis] = STEP * (x + self.column)
        xyz[..., 2] = STEP * (y + self.row)
        xyz += start[::-1]
        xyz[self.depth == 0] = -1
        return xyz


def clean(volume):
    # Suppress isolated foreground and close small pinholes. One vote per
    # face neighbour, no blending along a path through several sheets.
    cross = np.zeros((3, 3, 3), "u1")
    cross[:, 1, 1] = cross[1, :, 1] = cross[1, 1, :] = 1
    cross[1, 1, 1] = 0
    near = convolve((volume > 0).astype("u1"), cross, mode="constant")
    return (near >= 5) | ((volume > 0) & (near >= 2))


def section(volume, axis, scale=4):
    """Sample each ray every four voxels in-plane and pack native depth bins."""
    v = volume.swapaxes(1, 2) if axis else volume
    if (
        scale not in (2, 4)
        or v.ndim != 3
        or min(v.shape) * scale < 32
        or any(n * scale % 8 for n in v.shape)
    ):
        raise ValueError(
            "Expected a level-one or level-two box aligned to eight voxels"
        )
    stride = 4 // scale
    v = v[::stride, ::stride]
    n = 8 // scale
    packed = np.zeros((*v.shape[:2], v.shape[2] // n), "u1")
    for i in range(n):
        packed |= (v[:, :, i::n] > 0).astype("u1") * (
            ((1 << scale) - 1) << (8 - (i + 1) * scale)
        )
    return np.ascontiguousarray(packed)


def pieces(depth, row, col, axis, pitch, minimum):
    for i, j, d in connected(depth):
        if d.size * STEP**2 * 2.5 * (pitch / 10000) ** 2 < minimum:
            continue
        d = np.rint(4 * d) * 0.25
        sheet = Sheet(axis, row + i, col + j, d, 0.0)
        # Translation keeps Z=0 valid in the face-area convention.
        sheet.area = area_cm2(sheet.xyz((STEP, 0, 0)), pitch)
        if sheet.area >= minimum:
            yield sheet


def trace(mask, axis, pitch, kernel, minimum=0.05, limit=110, scale=4):
    packed = section(mask, axis, scale)
    w = packed.shape[1] // 2
    grid = Grid(0, STEP, w, 0, 0, pitch)
    groups = kernel.trace(
        packed,
        grid,
        minimum=128 if minimum >= 0.05 else 18,
        cost_limit=limit,
        capacity=200,
    )
    for points in groups:
        y, x = divmod(points[:, 0], w)
        top, left = int(y.min()), int(x.min())
        depth = np.full((np.ptp(y) + 1, np.ptp(x) + 1), np.nan, "f")
        depth[y - top, x - left] = points[:, 1] * 0.5 - (scale - 1) / 2
        depth[depth <= 0] = np.nan
        yield from pieces(regularize(depth), top, left, axis, pitch, minimum)


def consolidate(candidates, shape, pitch, minimum, tolerance=6):
    """Give first choice of a crossing to the largest chart.

    Rasterize each accepted vertex to its nearest angular-independent XYZ
    bin. Ignore contacts between distinct sheets traced along the same axis.
    Recompute connected faces after trimming competing views.
    """
    seen = np.zeros(tuple(n // 2 for n in shape), "u1")
    for sheet in sorted(candidates, key=lambda p: -p.area):
        z, c, r = sheet.coords()
        h = np.minimum(np.rint(r / STEP).astype(int), seen.shape[2 - sheet.axis] - 1)
        index = (z, c, h) if sheet.axis == 0 else (z, h, c)
        blocked = seen[index] & (1 << (1 - sheet.axis))
        if blocked.any():
            d = sheet.depth.copy()
            bad = blocked > 0
            d[z[bad] - sheet.row, c[bad] - sheet.column] = 0
            parts = pieces(
                np.where(d > 0, d, np.nan),
                sheet.row,
                sheet.column,
                sheet.axis,
                pitch,
                minimum,
            )
        else:
            parts = (sheet,)
        for p in parts:
            zz, cc, r = p.coords()
            # Cover the two closest lattice lines if a point lies halfway.
            base = (r // STEP).astype(int)
            for hh in (base, base + 1):
                ok = (abs(hh * STEP - r) <= tolerance) & (hh < seen.shape[2 - p.axis])
                key = (
                    (zz[ok], cc[ok], hh[ok])
                    if p.axis == 0
                    else (zz[ok], hh[ok], cc[ok])
                )
                seen[key] |= 1 << p.axis
            yield p


def unwrap(volume, pitch, kernel, minimum=0.05, limit=110, denoise=False, *, scale=4):
    if not 0.1 <= pitch <= 100 or not 0 < minimum <= 100:
        raise ValueError("Check pitch in microns and minimum cm²")
    mask = clean(volume) if denoise else volume
    candidates = [
        p for a in (0, 1) for p in trace(mask, a, pitch, kernel, minimum, limit, scale)
    ]
    yield from consolidate(
        candidates,
        np.array(mask.shape) * scale // 4,
        pitch,
        minimum,
        4 if scale == 2 else 6,
    )


def save(path, origin, items, source):
    desc = credit()
    desc.update(source)
    if "scan" not in source:
        raise ValueError("Identify the source scan")
    field = "CT ridge predictions" if source.get("model") == "tissue" else "M7 sections"
    method = "grid tracking, overlap removal"
    if source.get("march"):
        method = "local tangent propagation from mask peaks, opposing sweeps and midpoint checks"
        if source.get("inner_center") is not None:
            method += ", inward shift at broad launches"
        if source.get("anchor"):
            method += ", depth correction near the mark"
    if "phase" in source:
        method = "staggered grid tracking and rim extension with overlapping views"
        if source.get("joined"):
            method += ", contact-guided joining"
    if source.get("rim_steps"):
        method += f", {source['rim_steps']} steps of rim growth with site reservation"
    desc["changes"] = (
        f"Two orthogonal {field}, {method}, quarter-voxel depth quantization."
    )
    charts = []
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=5) as pack:
        for i, s in enumerate(items):
            name = f"sheet-{i:04d}"
            d = np.rint(s.depth * 4).astype("<u2")
            if not np.array_equal(d * 0.25, s.depth):
                raise ValueError("Depth outside quarter-voxel range")
            pack.writestr(
                name + ".bin",
                np.diff(d, axis=1, prepend=np.zeros_like(d[:, :1]))
                .astype("<u2")
                .tobytes(),
            )
            charts.append(
                {
                    "id": name,
                    "axis": s.axis,
                    "row": s.row,
                    "column": s.column,
                    "shape": d.shape,
                    "cm2": s.area,
                    "vertices": int((d > 0).sum()),
                }
            )
        data = {
            "format": "rectobridge-slab-1",
            "origin_zyx": list(map(int, origin)),
            "source": desc,
            "step": STEP,
            "sheets": charts,
        }
        pack.writestr("index.json", json.dumps(data, indent=1))
    return data


def sheets(path, limit=None):
    """Read in archive order, or request the largest N charts in decreasing area."""
    with ZipFile(path) as pack:
        data = json.loads(pack.read("index.json"))
        if data["format"] != "rectobridge-slab-1" or data["step"] != STEP:
            raise ValueError("Unsupported slab format")
        origin = data["origin_zyx"]
        if len(origin) != 3 or any(type(t) is not int or t < 0 for t in origin):
            raise ValueError("Invalid chart origin")
        rows = enumerate(data["sheets"])
        if limit is not None:
            if limit < 1:
                raise ValueError("Limit must be positive")
            rows = sorted(rows, key=lambda r: -r[1]["cm2"])[:limit]
        for i, s in rows:
            h, w = s["shape"]
            if not (
                all(type(t) is int and t >= 0 for t in (h, w, s["row"], s["column"]))
                and 1 <= h * w <= 4_000_000
                and s["axis"] in (0, 1)
                and s["id"] == f"sheet-{i:04d}"
            ):
                raise ValueError("Invalid chart metadata")
            key = s["id"] + ".bin"
            if pack.getinfo(key).file_size != 2 * h * w:
                raise ValueError("Bad depth stream")
            d = np.frombuffer(pack.read(key), "<u2").reshape(h, w)
            depth = d.cumsum(axis=1, dtype="u2").astype("f") * 0.25
            if np.count_nonzero(depth) != s["vertices"]:
                raise ValueError("Incorrect chart vertex count")
            sheet = Sheet(s["axis"], s["row"], s["column"], depth, s["cm2"])
            yield origin, s["id"], sheet


def export(path, dest, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for origin, name, s in sheets(path, limit):
        write_mesh(dest / (name + ".tifxyz"), s.xyz(origin), scale=1 / STEP)
