"""Make four TIFXYZ examples and view the seams against the original CT."""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from join import extend, write
from mates import grids, table
from plates import font
from prepare import HOST, Volume
from repair import read_mesh, write_mesh
from seam_test import ROOT, inputs
from turn_render import section

# Row and column in the joined grid. Chosen by local CT availability.
SITES = {
    13: (248, 136, "20250521125136-8.640um-1.2m-116keV"),
    146: (133, 184, "20250821151737-9.362um-1.2m-113keV"),
    327: (219, 169, "20250521135224-8.640um-1.2m-116keV"),
    575: (200, 172, "20250821151648-9.362um-1.2m-113keV"),
}
SIDE = 314
SPAN = 36


def pack(source, out):
    wanted = [
        (i, r, c)
        for i, r, c, _ in inputs(ROOT / "seam-pairs.csv", ROOT / "seam-contacts.npz")
        if i in SITES
    ]
    for idx, meta, a, b in grids(source, [r for _, r, _ in wanted]):
        key, r, c = wanted[idx]
        folder = out / str(key)
        if SITES[key][2] not in meta["scan"]:
            raise ValueError("Wrong scan")
        write_mesh(folder / "base.tifxyz", a)
        write_mesh(folder / "donor.tifxyz", b)
        write(folder / "joined.tifxyz", *extend(a, b, c), {}, [r["a"], r["b"]])


def archive(folder, path):
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as f:
        for key in SITES:
            for seg in ("base", "donor", "joined"):
                sub = folder / str(key) / (seg + ".tifxyz")
                names = ["x.tif", "y.tif", "z.tif", "meta.json"]
                if seg == "joined":
                    names.extend(["donor.png", "join.json"])
                for name in names:
                    f.write(sub / name, (sub / name).relative_to(folder))
        licence = ROOT.parent / "LICENSE"
        f.writestr(
            "LICENSE.txt",
            "ATLAS-15k coordinates copyright (c) 2026 Samir Lerognon\nhttps://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f\n\n"
            + licence.read_text("utf-8"),
        )


class Blocks:
    def __init__(self, cache, fetch):
        self.cache = cache
        self.fetch = fetch
        self.rows = []
        self.loaded = {}

    def use(self, scroll, scan):
        self.name = scroll
        self.loaded.clear()
        self.url = f"{HOST}{scroll}/volumes/{scan}-masked.zarr/0"
        self.source = Volume(self.url, scroll, self.cache) if self.fetch else None
        if (self.cache / scroll / "origin.txt").read_text() != self.url:
            raise ValueError(scroll)

    def read(self, key):
        if key not in self.loaded:
            x, y, z = key
            path = self.cache / self.name / f"{z}_{y}_{x}"
            if self.fetch:
                self.source.read(key)
            if path.with_suffix(".fill").exists():
                raise ValueError(path)
            raw = path.read_bytes()
            self.rows.append(
                {
                    "scroll": self.name,
                    "x": x,
                    "y": y,
                    "z": z,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
            self.loaded[key] = np.frombuffer(raw, "u1").reshape((128,) * 3)
        return self.loaded[key]

    def sample(self, xyz):
        p = xyz.reshape(-1, 3)
        base = np.floor(p).astype(int)
        value = np.zeros(len(p))
        for k in product((0, 1), repeat=3):
            grid = base + k
            weight = (1 - abs(grid - p)).prod(1)
            keys, ids = np.unique(grid // 128, axis=0, return_inverse=True)
            for i, key in enumerate(keys):
                take = (ids == i) & (weight > 0)
                if take.any():
                    block = self.read(tuple(key))
                    value[take] += (
                        weight[take] * block[tuple((grid[take] % 128).T[::-1])]
                    )
        return value.reshape(xyz.shape[:-1])


def grey(values, limits):
    low, high = limits
    return Image.fromarray(
        np.clip(255 * (values - low) / max(high - low, 1), 0, 255).astype("u1")
    )


def panels(folder, centre, blocks):
    grid, _ = read_mesh(folder)
    mask = np.array(Image.open(folder / "donor.png")) > 0
    row, col = centre
    sl = np.s_[row - SPAN : row + SPAN + 1, col - SPAN : col + SPAN + 1]
    patch = grid[sl]
    if (patch[:, :, 2] <= 0).any() or not mask[row, col]:
        raise ValueError("Incomplete site")
    y, x = np.mgrid[0 : 2 * SPAN + 1 : 0.5, 0 : 2 * SPAN + 1 : 0.5][
        :, : 4 * SPAN + 1, : 4 * SPAN + 1
    ]
    coords = np.stack(
        [
            map_coordinates(channel, [y, x], order=1)
            for channel in patch.transpose(2, 0, 1)
        ],
        -1,
    )
    tex = blocks.sample(coords)
    limits = np.percentile(tex, [1, 99])
    after = grey(tex, limits)
    before = after.copy()
    cover = map_coordinates(mask[sl].astype("f4"), [y, x], order=1) > 0
    before.paste(0, mask=Image.fromarray(cover))
    # The origin for the CT crop is expressed at voxel centres.
    xy = grid[row, col].astype(float)
    coords = np.stack([x - 2 * SPAN, y - 2 * SPAN, np.zeros_like(x)], axis=-1) + xy
    ct = blocks.sample(coords)
    image = grey(ct, np.percentile(ct, [1, 99])).resize(
        (SIDE * 3, SIDE * 3), Image.Resampling.BICUBIC
    )
    outline = ImageDraw.Draw(image)
    lines = section(grid, xy[2], xy[:2] - 2 * SPAN)
    for ink, width in [(0, 13), (255, 5)]:
        for p, q in (lines + 0.5) * (3 * SIDE / ct.shape[0]):
            outline.line([tuple(p), tuple(q)], ink, width)
    index = np.full(mask.shape, 255, "u1")
    index[grid[:, :, 2] > 0] = 30
    index[mask] = 166
    full = Image.fromarray(index)
    draw = ImageDraw.Draw(full)
    for i, color in [(0, 0), (2, 255)]:
        r = SPAN + i
        draw.rectangle((col - r, row - r, col + r, row + r), outline=color, width=2)
    full.thumbnail((SIDE - 12, SIDE - 12), Image.Resampling.LANCZOS)
    tile = Image.new("L", (SIDE, SIDE), 255)
    tile.paste(full, ((SIDE - full.width) // 2, (SIDE - full.height) // 2))
    return [tile, before, after, image], int(mask.sum()), xy


def figure(folder, cache, fetch, out):
    img = Image.new("L", (4 * (SIDE + 16) + 24, 4 * (SIDE + 68) + 68), 255)
    draw = ImageDraw.Draw(img)
    with (ROOT / "seam-pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    sources = Blocks(cache, fetch)
    for j, title in enumerate(
        ["Base and addition", "Before", "After", "XY through the join"]
    ):
        u = 18 + j * (SIDE + 16)
        draw.text((u, 10), title, 0, font=font(24))
        draw.line((u, 50, u + SIDE, 50), 0, width=2)
    for i, (key, (r, c, version)) in enumerate(SITES.items()):
        s = rows[key]["a"].split("-")[0]
        sources.use(s, version)
        views, n, xyz = panels(folder / str(key) / "joined.tifxyz", (r, c), sources)
        y = 60 + i * (SIDE + 68)
        draw.text(
            (18, y),
            f"{s}    /    Pair {key}    /    {n:,} donor vertices    /    XYZ "
            + "   ".join(f"{v:.1f}" for v in xyz),
            0,
            font=font(20),
        )
        for j, v in enumerate(views):
            img.paste(
                v.resize((SIDE, SIDE), Image.Resampling.LANCZOS),
                (18 + j * (SIDE + 16), y + 36),
            )
    with (out / "seam-views.jpg").open("xb") as f:
        img.save(f, "JPEG", quality=95)
    table(out / "seam-blocks.csv", sources.rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("examples", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.source:
        pack(args.source, args.examples)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.cache:
        figure(args.examples, args.cache, args.fetch, args.out)
    archive(args.examples, args.out / "seam-examples.zip")
