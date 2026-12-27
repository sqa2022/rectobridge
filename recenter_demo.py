"""Pack and replay two W059 extensions from the same site, without test labels."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import recenter
import transport
from repair import read_mesh, write_mesh
from ripple import Surface
from tracer import mask

HERE = Path(__file__).resolve().parent
CASES = {
    "short": "0139_w059__03_extend_side_k64_s40__L1",
    "long": "0139_w059__04_extend_side_k64_s80__L1",
}
INPUTS = (
    "known.png",
    "area.png",
    "sheet.tifxyz/meta.json",
    *(f"sheet.tifxyz/{c}.tif" for c in "xyz"),
)


def trace(folder, volume, model, slopes=False):
    g, meta = read_mesh(folder / "sheet.tifxyz", native=False)
    known, area = mask(folder / "known.png"), mask(folder / "area.png")
    np.testing.assert_array_equal(g[..., 2] > 0, known)
    pitch = 1 / meta["scale"][0]
    if slopes:
        q = transport.trace(volume, model, g, known, area, pitch)
    else:
        q = recenter.reconstruct(volume, g, known, area, pitch, model)
    np.testing.assert_array_equal(q[known], g[known])
    np.testing.assert_array_equal(q[..., 2] > 0, known | area)
    return q, meta


def build(root, source, archive):
    model = recenter.load()
    files = {"origin.txt", ".zarray"}
    read = source.block

    def record(z, y, x):
        files.add(f"{z}_{y}_{x}")
        return read(z, y, x)

    source.block = record
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as package:
        package.write(HERE / "NOTICE.md", "NOTICE.md")
        for name, case in CASES.items():
            folder = root / "cases" / case
            trace(folder, source, model)
            for entry in INPUTS:
                package.write(folder / entry, f"{name}/{entry}")
        for entry in sorted(files):
            package.write(source.cache / entry, f"m7/{entry}")


def replay(root, dest, slopes=False):
    cache = root / "m7"
    for f in ("origin.txt", ".zarray"):
        if not (cache / f).is_file():
            raise FileNotFoundError("Extract the extension example first")
    volume = Surface(cache)
    read = volume.block

    def local(z, y, x):
        if not (cache / f"{z}_{y}_{x}").is_file():
            raise FileNotFoundError("Missing m7 block in example")
        return read(z, y, x)

    volume.block = local
    model = transport.load() if slopes else recenter.load()
    for name in CASES:
        folder = root / name
        q, meta = trace(folder, volume, model, slopes)
        target = dest / (name + ".tifxyz")
        write_mesh(target, q, meta, scale=meta["scale"][0])
        check, _ = read_mesh(target, native=False)
        np.testing.assert_array_equal(q, check)
        print(target, int(mask(folder / "area.png").sum()), "proposed vertices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="Extracted demo or, with --build, the windings directory",
    )
    parser.add_argument(
        "output", type=Path, help="Destination for meshes or a fresh ZIP with --build"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument(
        "--transport", action="store_true", help="Replay with the slope model"
    )
    parser.add_argument("--cache", type=Path, default=Path("m7"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.build:
        build(args.folder, Surface(args.cache), args.output)
    else:
        replay(args.folder, args.output, args.transport)


if __name__ == "__main__":
    main()
