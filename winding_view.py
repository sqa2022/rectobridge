"""Link a measured CT section, the original turn and an added winding patch."""

import argparse
import base64
import io
import json
import tempfile
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import map_coordinates

from join_scan import crop, fetch, keys, sample, url
from repair import write_mesh
from rim import SCROLLS
from strip_view import stretch
from turn_test import reference

CASES = {"PHerc1451": ("t011_w005", 1196, 85), "PHerc0332": ("t047_w049", 631, 679)}
PAPER, PATCH = (255, 178, 66), (68, 238, 220)


def section(g, centre, z, radius=124):
    """XY intersections of grid edges. Return UV in grid units as well."""
    points = []
    for axis in (0, 1):
        p = g.swapaxes(0, axis)
        h = p[:, :, 2]
        i, j = np.nonzero((h[1:] > z) != (h[:-1] > z))
        a, b = p[i, j], p[i + 1, j]
        keep = (a[:, 2] > 0) & (b[:, 2] > 0)
        a, b, i, j = a[keep], b[keep], i[keep], j[keep]
        f = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        xy = a[:, :2] + (b[:, :2] - a[:, :2]) * f[:, None] - centre[:2] + radius
        uv = np.stack((j, i + f) if axis == 0 else (i + f, j), 1)
        points.append(np.hstack([xy, uv]))
    q = np.vstack(points)
    return q[((q[:, :2] >= 0) & (q[:, :2] <= 2 * radius)).all(1)]


def png(im):
    stream = io.BytesIO()
    Image.fromarray(im).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def project(data, lo, patch):
    coords = np.array(np.meshgrid(*([np.linspace(0, 20, 181)] * 2), indexing="ij"))
    p = np.stack(
        [map_coordinates(q, coords, order=1) for q in patch.transpose(2, 0, 1)], -1
    )
    du, dv = np.gradient(p, axis=(0, 1))
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    return stretch(np.max([sample(data, p + i * n, lo) for i in range(-3, 4)], axis=0))


def preview(slab, texture, before, after):
    def overlay(frame, groups):
        out = np.repeat(frame[..., None], 3, axis=2)
        for points, colour in groups:
            for x, y in np.rint(points).astype(int):
                out[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = colour
        return out

    a = [(before[:, :2], PAPER)]
    b = a + [(after[:, :2], PATCH)]
    sections = [slab, overlay(slab, a), overlay(slab, b)]
    plane = overlay(texture, [(after[:, 2:] * 9, PATCH)])
    frames = [
        Image.fromarray(v).convert("RGB").resize((400, 400)) for v in [*sections, plane]
    ]
    image = Image.new("RGB", (1624, 400), "white")
    for i, im in enumerate(frames):
        image.paste(im, (408 * i, 0))
    return image


def write_example(scan, root, cache, out, download=False):
    key, y, x = CASES[scan]
    name = scan + "_" + key
    volume, um, *_ = SCROLLS[scan]
    area = np.s_[y - 10 : y + 11, x - 10 : x + 11]
    g = reference(root, name)[area].copy()
    state = tifffile.imread(root / name / "support.tif")[area].copy()
    if g.shape != (21, 21, 3) or g.min() <= 0 or state[10, 10] != 4:
        raise ValueError("Unexpected surface or support")
    patch = g * 0.25
    mid = np.rint(patch[10, 10]).astype(int)
    raw = reference(root, scan + "_" + key.split("_")[0]) * 0.25
    lo = np.minimum(mid - [124, 124, 14], np.floor(patch.min((0, 1))).astype(int) - 10)
    hi = np.maximum(mid + [124, 124, 14], np.ceil(patch.max((0, 1))).astype(int) + 10)
    if download:
        fetch(cache, scan, keys(lo, hi), 3, 0.12)
    if (cache / scan / "origin.txt").read_text().strip() != url(scan):
        raise ValueError("Different volume")
    data = crop(cache, scan, lo, hi)
    texture = project(data, lo, patch)
    i, j, k = mid - lo
    stack = stretch(data[k - 12 : k + 13, j - 124 : j + 125, i - 124 : i + 125])
    frames = []
    for z, slab in enumerate(stack, int(mid[2]) - 12):
        before = section(raw, mid, z)
        after = section(patch, mid, z)
        if z == mid[2]:
            preview(slab, texture, before, after).save(out / (scan + ".png"))
        frames.append(
            {
                "z": z,
                "ct": png(slab),
                "a": before[:, :2].round(3).tolist(),
                "b": after.round(3).tolist(),
            }
        )
    case = {
        "scan": scan,
        "volume": volume,
        "centre": mid.tolist(),
        "surface": name,
        "texture": png(texture),
        "flags": state.tolist(),
        "xyz": g.round(3).tolist(),
        "frames": frames,
    }
    html = Path(__file__).with_name("winding_view.html").read_text(encoding="utf-8")
    (out / (scan + ".html")).write_text(
        html.replace("/*CASE*/", json.dumps(case, separators=(",", ":"))),
        encoding="utf-8",
    )
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        path = Path(scratch) / str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{url(scan)}#{name}-{x}-{y}")
        )
        write_mesh(path, g, {"volume_id": volume, "voxel_size": um}, scale=1 / 36)
        tifffile.imwrite(path / "support.tif", state, metadata=None)
        if not np.array_equal(reference(path.parent, path.name), g):
            raise ValueError("XYZ round trip failed")
        with ZipFile(out / (scan + ".zip"), "w", compression=ZIP_DEFLATED) as archive:
            for f in sorted(path.iterdir()):
                archive.writestr(path.name + "/" + f.name, f.read_bytes())
            archive.writestr(
                "NOTICE.md", Path(__file__).with_name("NOTICE.md").read_bytes()
            )
    return case


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", choices=CASES)
    for key in ("fused", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c = write_example(a.scan, a.fused, a.cache, a.out, a.fetch)
    print(c["centre"], [(len(f["a"]), len(f["b"])) for f in c["frames"][::6]])
