"""Package controls, reconstructed windings and an offline W059 input."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from front import angles
from grid_study import TURNS
from plates import font
from repair import read_mesh
from turn_book import colors
from turn_test import reference
from winding import initialize

HERE = Path(__file__).resolve().parent


def package(work, profiles, dest):
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as z:
        z.write(HERE / "NOTICE.md", "NOTICE.md")
        for i in sorted(TURNS):
            for kind in ("controls", "fit"):
                root = work / f"w{i:03}" / f"{kind}.tifxyz"
                name = f"PHerc0139-w{i:03}-{kind}.tifxyz"
                for c in "xyz":
                    z.write(root / f"{c}.tif", name + "/" + c + ".tif")
                meta = json.loads((root / "meta.json").read_bytes())
                meta["uuid"] = name
                z.writestr(name + "/meta.json", json.dumps(meta))
        z.write(profiles / "w059-8.npz", "w059-probes.npz")


def overview(work, refs, output):
    """Paired error maps at constant grid scale, ordered by winding number."""
    rows = []
    for i in sorted(TURNS):
        folder = work / f"w{i:03}"
        pins, _ = read_mesh(folder / "controls.tifxyz", native=False)
        base, ok, fixed = initialize(pins, 8)
        model, _ = read_mesh(folder / "fit.tifxyz", native=False)
        np.testing.assert_array_equal(model[fixed], base[fixed])
        truth = reference(refs, f"0139_w{i:03}")
        n = angles(truth, truth[..., 2] > 0).reshape(truth.shape)
        region = np.s_[: len(base), : base.shape[1]]
        mask = ok & (truth[region][..., 2] > 0) & ~fixed
        maps = []
        for q in (base, model):
            delta = np.abs(np.sum((q - truth[region]) * n[region], -1))
            image = Image.fromarray(colors(delta, mask, fixed))
            maps.append(image)
        rows.append((i, maps))
    width = max(ims[0].width for _, ims in rows)
    height = max(ims[0].height for _, ims in rows)
    groups = 4
    stride = width * 2 + 60
    canvas = Image.new(
        "RGB",
        (
            groups * stride + 32,
            75 + ((len(rows) + groups - 1) // groups) * (height + 76),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 10),
        "PHerc0139     Cubic (left) and learned (right)     |     Normal error in voxels",
        font=font(28),
        fill="black",
    )
    for j, (label, c) in enumerate(
        [
            ("up to 2", (34, 119, 115)),
            ("2 to 6", (236, 175, 81)),
            ("over 6", (179, 56, 38)),
            ("control", (24, 32, 32)),
        ]
    ):
        x = 20 + 195 * j
        draw.rectangle((x, 46, x + 18, 64), fill=c)
        draw.text((x + 28, 42), label, fill="black", font=font(21))
    for j, (i, ims) in enumerate(rows):
        x = 22 + j % groups * stride
        y = 85 + j // groups * (height + 76)
        draw.text(
            (x, y),
            f"W{i:03}" + ("   development" if i == 56 else ""),
            fill="black",
            font=font(24),
        )
        for k, image in enumerate(ims):
            canvas.paste(image, (x + k * (width + 8), y + 36))
    canvas.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    overview(args.work, args.refs, args.output / "native-grid.png")
    package(args.work, args.profiles, args.output / "native-grid.zip")
