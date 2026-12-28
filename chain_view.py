"""Write a local, offline map of every edge between two source windings."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from chain_probe import compare, crossings, edges


def background(labels):
    image = Image.fromarray(
        np.where(labels == 0, 255, np.where(labels % 2, 164, 219)).astype("u1")
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(folder, cache, library, out):
    items = sorted(folder.glob("strip-*"))
    panels = [list(crossings(d)) for d in items]
    mask, near, same = compare([edge for p in panels for edge in p], cache, library)
    data = []
    start = 0
    for path, panel in zip(items, panels, strict=True):
        with np.load(path / "source.npz", allow_pickle=False) as file:
            labels = file["owner"]
            src = file["rc"]
        seams = []
        for k, (a, b, xyz) in enumerate(panel, 1):
            rc = edges(labels, k)
            address = src[rc[..., 0], rc[..., 1]]
            stop = start + len(rc)
            flags = np.where(near[start:stop], np.where(same[start:stop], 1, 2), 0)
            values = np.column_stack(
                (
                    rc.reshape(-1, 4),
                    address.reshape(-1, 4),
                    xyz.reshape(-1, 6),
                    mask[start:stop],
                    flags,
                )
            ).round(4)
            seams.append({"names": [a, b], "points": values.tolist()})
            start = stop
        data.append({"name": path.name, "image": background(labels), "seams": seams})
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with out.open("x", encoding="utf-8") as f:
        f.write(template.replace("__CHAINS__", payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "library", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    build(args.folder, args.cache, args.library, args.output)
