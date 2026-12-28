"""Build a local bridge inspector next to a scroll desk with four-pixel ink images."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from join_evidence import bridges, witnesses
from join_ply import layout
from rim import SCROLLS
from turn_test import reference


def evidence(folder, sources, cache, windings, library):
    groups = list(bridges(folder, sources))
    mask, near, same = witnesses(groups, cache, windings, library)
    result = {}
    start = 0
    for left, right, points in groups:
        sl = slice(start, start + len(points))
        result[left, right] = (
            np.column_stack([mask[:, sl].T, near[sl, 4], same[sl]]).astype(int).tolist()
        )
        start += len(points)
    return result


def panels(doc, sources, check):
    names, seams, step = layout(doc)
    left = reference(sources, names[0])
    for u, v, rc in zip(names[:-1], names[1:], seams, strict=True):
        right = reference(sources, v)
        r, x, s, y = rc.T
        band = np.stack(
            [
                p[i + dy, j]
                for dy in (0, 1)
                for p, i, j in (
                    (left, r, x - 1),
                    (left, r, x),
                    (right, s, y),
                    (right, s, y + 1),
                )
            ],
            axis=1,
        )
        if not (np.isfinite(band) & (band > 0)).all():
            raise ValueError("Missing bridge surround")
        yield {
            "left": u,
            "right": v,
            "rc": rc.tolist(),
            "xyz": band.tolist(),
            "probe": check.get((u, v)),
            "step": step,
        }
        left = right


def build(output, root, inputs, check, ink):
    strips = []
    for sc in SCROLLS:
        if sc not in inputs:
            continue
        for file in sorted((root / sc).glob(sc + "_t*.json")):
            doc = json.loads(file.read_text())
            data = list(panels(doc, inputs[sc], check))
            if any(not (ink / (name + ".jpg")).is_file() for name in doc["sources"]):
                raise ValueError("Missing local ink images")
            strips.append(
                {
                    "name": file.stem,
                    "scan": doc["scan"],
                    "um": SCROLLS[sc][1],
                    "edges": data,
                }
            )
    if not strips:
        raise ValueError("No strips")
    strips.sort(key=lambda s: -len(s["edges"]))
    output.mkdir(parents=True, exist_ok=False)
    import os

    prefix = Path(os.path.relpath(ink, output)).as_posix() + "/"
    payload = {"ink": prefix, "strips": strips}
    (output / "rolls.js").write_text(
        "const rolls=" + json.dumps(payload, separators=(",", ":")) + ";\n"
    )
    for src, dst in [
        ("join_view.html", "index.html"),
        ("join_view.js", "join_view.js"),
    ]:
        shutil.copyfile(Path(__file__).with_name(src), output / dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strips", type=Path)
    p.add_argument("ink", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--source", nargs=2, action="append", metavar=("SCROLL", "DIR"), required=True
    )
    p.add_argument(
        "--evidence", nargs=3, type=Path, metavar=("M7", "WINDINGS", "LIBRARY")
    )
    args = p.parse_args()
    roots = {sc: Path(path) for sc, path in args.source}
    check = {}
    if args.evidence:
        check = evidence(args.strips / "PHerc0139", roots["PHerc0139"], *args.evidence)
    build(args.output, args.strips, roots, check, args.ink)
