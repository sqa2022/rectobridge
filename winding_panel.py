"""Keep the largest panel of an ordered scan with its angles and flattened UV."""

import argparse
import json
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy.ndimage import map_coordinates

from atlas_uv import coordinates
from helix_flat import distortions
from radial import sheets
from repair import write_mesh


def pack(path, out):
    with ZipFile(path) as z:
        meta = json.loads(z.read("index.json"))
        item = max(meta["sheets"], key=lambda s: s["cm2"])
        tag = item["name"]
        binary = z.read(tag + ".bin")
        item["name"] = "sheet-0000"
        meta.update(sheets=[item], cm2=item["cm2"], original=tag)
    with ZipFile(out, "x") as z:

        def put(name, data):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=8)

        put("index.json", json.dumps(meta, indent=1) + "\n")
        put("sheet-0000.bin", binary)
        put("NOTICE.md", Path(__file__).with_name("NOTICE.md").read_bytes())
    ((grid, details, panel),) = sheets(out, allow_strips=True)
    if np.count_nonzero(panel.radius) != details["vertices"]:
        raise ValueError("Vertex count changed in transit")
    step = 8
    uv, margin, fitted = coordinates(panel, grid, step)
    square, flat = distortions(panel, uv, step, grid)
    scan, volume = meta["source"]["scan"].split()
    info = {
        "scan": scan,
        "volume": volume,
        "source_panel": tag,
        "cm2": round(item["cm2"], 5),
        "vertices": item["vertices"],
        "triangles": len(flat),
        "fitted": int(fitted),
        "margin": round(margin, 6),
        "square_within10": int(np.sum(square <= 0.10)),
        "flat_within10": int(np.sum(flat <= 0.10)),
    }
    with ZipFile(out, "a") as z:
        put("control.f64", uv.astype("<f8").tobytes())
        put(
            "control.json",
            json.dumps(dict(step=step, shape=uv.shape, **info), indent=1) + "\n",
        )
    return info


def read(path):
    ((grid, _, panel),) = sheets(path, allow_strips=True)
    with ZipFile(path) as z:
        record = json.loads(z.read("control.json"))
        uv = np.frombuffer(z.read("control.f64"), "<f8").reshape(record["shape"])
    return grid, panel, uv, record


def resample(path, out, step=16):
    """Invert a monotone flattening to sample a square UV lattice."""
    grid, panel, uv, meta = read(path)
    raw = panel.xyz(grid)
    h, w = panel.radius.shape
    if step < 1:
        raise ValueError("Step must be positive")
    limit = np.ceil(uv.max(axis=(1, 2)) / step).astype(int) + 1
    if np.prod(limit) > 32_000_000:
        raise ValueError("Use a coarser sampling step")
    xyz = np.full((*limit[::-1], 3), -1, "f")
    # Spatial index of control quads. Refine each inverse by Newton steps in
    # the original bilinear cell, and reject iterates outside its footprint.
    for xx, yy, col, row in lattice(uv, step, meta["step"]):
        ok = (col <= w - 1) & (row <= h - 1)
        xyz[yy[ok], xx[ok]] = interpolate(raw, row[ok], col[ok])
    # VC3D writes only points belonging to at least one complete quad.
    live = xyz[..., 2] > 0
    cells = live[:-1, :-1] & live[1:, :-1] & live[:-1, 1:] & live[1:, 1:]
    used = np.zeros_like(live)
    for y, x in ((0, 0), (1, 0), (0, 1), (1, 1)):
        used[y : y + len(cells), x : x + cells.shape[1]] |= cells
    xyz[~used] = -1
    key = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"rectobridge/{meta['volume']}/{meta['source_panel']}/{step}",
    )
    folder = out / str(key)
    write_mesh(
        folder,
        xyz,
        {"volume_id": meta["volume"], "voxel_size": grid.voxel_um},
        scale=1 / step,
        compression="deflate",
    )
    return folder


def lattice(uv, step, stride):
    cells = np.lib.stride_tricks.sliding_window_view(uv, (2, 2), axis=(1, 2))
    cells = cells.reshape(2, -1, 2, 2)
    for start in range(0, cells.shape[1], 512):
        tile = cells[:, start : start + 512]
        lo = np.ceil(tile.min((2, 3)) / step).astype(int)
        hi = np.floor(tile.max((2, 3)) / step).astype(int)
        span = np.maximum(0, hi - lo + 1)
        counts = span.prod(0)
        if not counts.any():
            continue
        if counts.sum() > 4_000_000:
            raise ValueError("Use a coarser sampling step")
        k = np.repeat(np.arange(len(counts)), counts)
        offset = np.arange(len(k)) - (np.cumsum(counts) - counts)[k]
        y, x = divmod(offset, span[0, k])
        xx, yy = x + lo[0, k], y + lo[1, k]
        j, i = divmod(k + start, uv.shape[2] - 1)
        s, t, valid = inverse(
            tile[:, k].transpose(0, 2, 3, 1), np.stack([xx, yy]) * step
        )
        yield xx[valid], yy[valid], (i + s)[valid] * stride, (j + t)[valid] * stride


def inverse(corners, points):
    a = corners[:, 0, 0]
    b = corners[:, 0, 1] - a
    c = corners[:, 1, 0] - a
    d = corners[:, 1, 1] - a - b - c
    q = points - a
    s = t = 0.5
    for _ in range(6):
        u = b[0] + d[0] * t
        v = b[1] + d[1] * t
        w = c[0] + d[0] * s
        z = c[1] + d[1] * s
        x = q[0] - u * s - c[0] * t
        y = q[1] - v * s - c[1] * t
        det = u * z - v * w
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.clip(s + (x * z - y * w) / det, -1, 2)
            t = np.clip(t + (y * u - x * v) / det, -1, 2)
    residual = q - b * s - c * t - d * s * t
    ok = (s >= -1e-8) & (s <= 1 + 1e-8) & (t >= -1e-8) & (t <= 1 + 1e-8)
    return s.clip(0, 1), t.clip(0, 1), ok & (np.abs(residual).max(0) < 1e-5)


def interpolate(raw, row, col):
    y = np.minimum(np.floor(row).astype(int), raw.shape[0] - 2)
    x = np.minimum(np.floor(col).astype(int), raw.shape[1] - 2)
    valid = np.logical_and.reduce(
        [raw[y + a, x + b, 2] > 0 for a in (0, 1) for b in (0, 1)]
    )
    out = np.stack(
        [map_coordinates(v, [row, col], order=1) for v in raw.transpose(2, 0, 1)], 1
    )
    out[~valid] = -1
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--step", type=int, default=16)
    a = p.parse_args()
    if a.pack:
        print(pack(a.path, a.out))
    else:
        if a.step < 1:
            p.error("Step must be positive")
        print(resample(a.path, a.out, a.step))
