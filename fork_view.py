"""Pack all sections and prediction paths into one self-contained review page."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fork import choose
from fork_bench import ROOT, SERIES
from fork_plane import read_local, section
from fork_score import key, ranked


def encode(v):
    """Mean section and individual planes with a common contrast scale."""
    h, w = v.shape[1:]
    stack = np.vstack([v.mean(axis=0), *v])
    low, high = np.percentile(v, [1, 99])
    image = Image.fromarray(
        np.clip((stack - low) * 255 / max(1.0, high - low), 0, 255).astype("u1")
    )
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=91)
    return {
        "w": w,
        "h": h,
        "layers": len(v),
        "img": base64.b64encode(buffer.getvalue()).decode(),
    }


class Review:
    def __init__(self, local=False):
        self.keys = (
            {}
            if local
            else {(name, *key(r)): r for name in SERIES for r in ranked(name)}
        )
        self.cases = []

    def add(self, row, plane, v, d):
        case = self.keys.get((row["series"], *key(row)), {})
        self.cases.append(
            dict(
                series=row["series"],
                scroll=row["scroll"],
                place=row["place"],
                key=case.get("key", ""),
                one=case.get("one", ""),
                ridge=case.get("ridge", "-"),
                start=case.get("start", ""),
                choice="A" if d.score > 0 else "B" if d.score < 0 else "",
                confidence=round(d.confidence, 8),
                curves=d.curves.round(2).tolist(),
                marks=plane.marks.round(5).tolist(),
                origin=plane.origin.tolist(),
                axes=plane.axes.tolist(),
                **encode(v),
            )
        )

    def save(self, path):
        template = (ROOT / "fork_view.html").read_text(encoding="utf-8")
        payload = json.dumps(
            self.cases, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c")
        with path.open("x", encoding="utf-8") as f:
            f.write(template.replace("/*CASES*/[]", payload))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "array",
        type=Path,
        help="Local level-2 ZYX .npy or Zarr array, 9.596 micrometres per voxel",
    )
    p.add_argument("output", type=Path)
    p.add_argument(
        "--xyz",
        type=float,
        nargs=9,
        required=True,
        help="P A B as level-zero XYZ triples, 2.399 micrometres per voxel",
    )
    args = p.parse_args()
    if args.array.suffix == ".npy":
        v = np.load(args.array, mmap_mode="r", allow_pickle=False)
    else:
        import zarr

        v = zarr.open_array(str(args.array), mode="r")
    plane = section(np.asarray(args.xyz).reshape(3, 3))
    cut = read_local(v, plane)
    d = choose(cut, plane.marks)
    review = Review(local=True)
    review.add({"series": "local", "scroll": "Local", "place": "1"}, plane, cut, d)
    review.save(args.output)


if __name__ == "__main__":
    main()
