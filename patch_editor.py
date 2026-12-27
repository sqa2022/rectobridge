"""Build an offline CT editor and export high-priority patches from one winding."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from adjacent import field, mesh, prioritise, probes, select, signal
from head_to_head import source
from layer_slices import strips
from layer_texture import choose
from layers import ROOT, SEGMENTS, download
from next_layer import predict, read_model
from repair import read_mesh, write_mesh
from review import contrast
from turn_book import encode
from turn_render import texture
from turn_test import cm2
from winding import SCALE


def window(mask, score, centre=None):
    y, x = centre if centre is not None else choose(mask, score)
    if y < 24 or x < 24 or y + 24 >= mask.shape[0] or x + 24 >= mask.shape[1]:
        raise ValueError("Crop outside grid")
    box = np.s_[y - 24 : y + 25, x - 24 : x + 25]
    if not mask[box].all():
        raise ValueError("Incomplete source crop")
    return box


def pack(path, i, grid, profile, proposed):
    title = f"w{i:03}"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write_mesh(root / f"{title}.tifxyz", grid, scale=SCALE)
        write_mesh(root / f"from-{title}-candidate.tifxyz", proposed, scale=SCALE)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.glob("*/*")):
                z.write(f, f.relative_to(root))
            z.write(profile, f"{title}-m7.npz")
            z.write(ROOT / "NOTICE.md", "NOTICE.md")
            z.writestr(
                "README.txt",
                f"PHerc0139 t2, starting surface {SEGMENTS[i]}, scan 20250728140407.\n"
                "The second segment is an unverified proposal. Review against CT.\n"
                "To regenerate the proposed geometry from the RectoBridge repository, "
                "extract this archive to example and run\n"
                f"python adjacent.py example/{title}.tifxyz fresh.tifxyz "
                f"--profiles example/{title}-m7.npz --keep 0.25\n",
            )


def arrays(grid, mask, normals, dist, score, centre):
    box = window(mask, score, centre)
    full = np.zeros_like(grid)
    full[mask] = normals
    rank = np.argsort(np.argsort(-score, kind="stable"), kind="stable")
    return {
        "origin": [int(s.start) for s in box],
        "p": grid[box],
        "n": full[box],
        "offsets": field(mask, dist)[box],
        "rank": field(mask, 100 * rank / len(rank))[box],
    }


def view(volume, data):
    p, n = data["p"], data["n"]
    q = p + n * data["offsets"][..., None]
    surface, _ = texture(volume, q, np.ones(p.shape[:2], bool), 20)
    return {
        "texture": encode(contrast(surface)),
        "cuts": [
            encode(strips(volume, pts, normals).reshape(-1, 961), "png")
            for pts, normals in ((p, n), (p.swapaxes(0, 1), n.swapaxes(0, 1)))
        ],
    }


def write_html(path, i, data, images):
    y, x = data["origin"]
    record = {
        "id": f"0139-w{i:03}-r{y}-c{x}",
        "source": SEGMENTS[i],
        "w": 49,
        "h": 49,
        "scale": SCALE,
        **images,
        **{
            k: v.reshape(-1).tolist() if isinstance(v, np.ndarray) else v
            for k, v in data.items()
        },
    }
    template = (ROOT / "patch_editor.html").read_text(encoding="utf-8")
    html = template.replace(
        "/*EXPORT*/", (ROOT / "segment.js").read_text(encoding="utf-8")
    )
    html = html.replace(
        "/*DATA*/", json.dumps(record, separators=(",", ":"), allow_nan=False)
    )
    path.write_text(html, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=int, choices=SEGMENTS, default=59)
    parser.add_argument("--centre", nargs=2, type=int, metavar=("ROW", "COL"))
    parser.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("chunks"))
    parser.add_argument("--m7", type=Path, default=Path("m7"))
    parser.add_argument(
        "--archive", type=Path, help="Also package source and whole-winding proposal"
    )
    args = parser.parse_args()
    i = args.source
    grid, _ = read_mesh(download(args.refs, i), native=False)
    mask, p, n = probes(grid)
    cache = args.profiles or args.out.with_suffix(".npz")
    profile = signal(grid, p, n, args.m7, cache)
    dist, confidence = predict(read_model(), profile, mask)
    score = prioritise(mask, confidence)
    data = arrays(grid, mask, n, dist, score, args.centre)
    if args.archive:
        proposed = mesh(p, n, mask, dist, select(score, 0.25))
        keep = proposed[..., 2] > 0
        pack(args.archive, i, grid, cache, proposed)
        print("Candidate vertices", keep.sum(), "source cm^2", round(cm2(grid, keep), 3))
    print("First row and column", data["origin"], flush=True)
    images = view(source("PHerc0139", args.cache), data)
    write_html(args.out, i, data, images)


if __name__ == "__main__":
    main()
