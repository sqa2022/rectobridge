"""Compute Winding Join correspondences from verified local Sheetwalk archives."""

import argparse
import hashlib
import io
import json
import lzma
import re
import tarfile
from pathlib import Path

import numpy as np
import tifffile

ARCHIVES = {
    "0211": "b075c6b6665e2f084f289a22cc92403f833823799463db165aa4a0c0eec65737",
    "1447": "3c25e9e174e0d8e20d626706a1a61a6275990a2497d2c53ef0c1830aadf75684",
    "0139": "2997a672d2c1e6cd9570f2049fa0881733106345467f3a2a7f22897bb47fc83f",
}


def stream(folder, code):
    """Collect only XYZ and metadata. All tar entries stay off disk."""
    path = folder / ("PHerc" + code + "-windings.tar.xz")
    pattern = re.compile(
        r"PHerc" + code + r"/windings/(w[0-9]{3})/([xyz]\.tif|meta\.json)"
    )
    parts = {}
    seen = set()
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != ARCHIVES[code]:
            raise ValueError("Expected Sheetwalk scrolls-1.1.0")
        raw.seek(0)
        with (
            lzma.LZMAFile(raw) as src,
            tarfile.open(fileobj=src, mode="r|", bufsize=1 << 20) as tar,
        ):
            for item in tar:
                m = pattern.fullmatch(item.name.removeprefix("./"))
                if not m or not item.isfile() or item.issparse():
                    continue
                if not 0 < item.size <= 38 * 2**20 or m.groups() in seen:
                    raise ValueError("Bad or duplicate record")
                seen.add(m.groups())
                name, key = m.groups()
                with tar.extractfile(item) as f:
                    parts.setdefault(name, {})[key] = f.read()
                if len(parts[name]) == 4:
                    yield name, parts.pop(name)
    if parts:
        raise ValueError("Incomplete grid")


def decode(geom, name, items, layout):
    meta = json.loads(items["meta.json"])
    scale = np.asarray(meta["scale"])
    if scale.shape != (2,) or scale[0] <= 0 or scale[0] != scale[1]:
        raise ValueError("Unexpected spacing")
    step = 1 / float(scale[0])
    u, v = layout["order"]
    xyz = np.stack(
        [tifffile.imread(io.BytesIO(items[a + ".tif"]))[::u, ::v] for a in "xyz"],
        axis=2,
    ).astype("f", copy=False)
    ok = np.isfinite(xyz).all(2) & (xyz > 0).all(2)
    xyz[~ok] = np.nan
    return geom.Grid(
        name,
        xyz,
        ok,
        step,
        (u, v),
        layout["um"] * step * 0.001,
        meta.get("volume_uuid"),
        meta.get("scale_factor"),
    )


def neighbours(folder, code, layout, geom):
    """Yield the outer and inner winding in that order, regardless of tar order."""
    n = len(layout["origins"])
    saved = {}
    done = set()
    for name, fields in stream(folder, code):
        i = int(name[1:])
        if name not in layout["origins"] or i in saved:
            raise ValueError("Unexpected sheet")
        saved[i] = decode(geom, name, fields, layout)
        for j in (i - 1, i):
            if j in saved and j + 1 in saved and j not in done:
                yield saved[j + 1], saved[j]
                done.add(j)
        for j in (i - 1, i, i + 1):
            if j in saved and (j == 1 or j - 1 in done) and (j == n or j in done):
                del saved[j]
    if done != set(range(1, n)):
        raise ValueError("Missing adjacent pair")


def run(folder, code, layout, output):
    from windingjoin import geometry

    if output.exists():
        raise FileExistsError(output)
    rows = {}
    spacing = None
    for left, right in neighbours(folder, code, layout, geometry):
        name = left.name + "-" + right.name
        mm, match = left.mm, geometry.match(left, right)
        if spacing is not None and spacing != mm:
            raise ValueError("Grid spacing changed")
        spacing = mm
        rows[name] = match
        if len(rows) == 1 or len(rows) % 20 == 0:
            print(code, len(rows), name, mm, match.shape, flush=True)
    with output.open("xb") as f:
        np.savez_compressed(f, mm=spacing, **rows)
    print(code, len(rows), sum(map(len, rows.values())), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=ARCHIVES)
    p.add_argument("archives", type=Path)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    layout = json.loads(
        (opt.checkout / "results" / opt.code / "layout.json").read_text()
    )
    run(opt.archives, opt.code, layout, opt.out)
