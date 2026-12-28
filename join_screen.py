"""Recheck support after removing CT warnings. Preserve the original assembly."""

import argparse
import json
from pathlib import Path

import numpy as np

from height_check import summarize
from join_angle import ACROSS
from join_ply import chart, layout
from join_report import cutoffs, load_runs
from join_roll import save_csv
from join_sites import spacing
from rim import SCROLLS


def area(a, b, c, d):
    """Triangle split along a–c, in squared voxel units."""
    diagonal = c - a
    parts = [np.linalg.norm(np.cross(x - a, diagonal), axis=-1) for x in (b, d)]
    return (parts[0] + parts[1]) * 0.5


def paper(root, scan, name):
    xyz, _, faces = chart(root, name)
    total = 0.0
    for i in range(0, len(faces), 128):
        r, c = np.where(faces[i : i + 128])
        r += i
        total += area(xyz[r, c], xyz[r, c + 1], xyz[r + 1, c + 1], xyz[r + 1, c]).sum(
            dtype=float
        )
    return total * (SCROLLS[scan][1] / 10000) ** 2


def pieces(doc, sites, keep):
    """Split at seams that fail the original eight-face / 16-row minimum."""
    names, seams, _ = layout(doc)
    start = 0
    bridges = []
    for j in range(len(names)):
        if j < len(seams):
            take = (
                (sites["kind"] == "join")
                & (sites["left"] == names[j])
                & (sites["right"] == names[j + 1])
            )
            if not np.array_equal(sites["address"][take], seams[j]):
                raise ValueError("Recipe differs from the frozen sites")
            active = sites["address"][take & keep]
            if len(active) >= 8 and np.ptp(active[:, ::2], axis=0).min() >= 15:
                bridges.append(active.tolist())
                continue
        if bridges:
            part = doc.copy()
            part["bridges"] = bridges
            for k in ("sources", "vertices", "faces"):
                part[k] = doc[k][start : j + 1]
            layout(part)
            yield part
        start = j + 1
        bridges = []


def compare(scan, docs, s, t, cut, areas, out):
    join = s["kind"] == "join"
    for label, ok in (("geometric", join), ("screened", join & (t[:, ACROSS] < cut))):
        selected = [part for doc in docs for part in pieces(doc, s, ok)]
        maps = [m for doc in selected for m in doc["sources"]]
        if len(maps) != len(set(maps)):
            raise ValueError("Repeated chart")
        keys = {
            (a, b)
            for doc in selected
            for a, b in zip(doc["sources"][:-1], doc["sources"][1:], strict=True)
        }
        retain = ok & np.array(
            [(a, b) in keys for a, b in zip(s["left"], s["right"], strict=True)]
        )
        for doc in selected:
            if label == "screened":
                f = out / (
                    doc["sources"][0] + "-" + doc["sources"][-1].split("_")[1] + ".json"
                )
                with f.open("x") as dst:
                    json.dump(doc, dst, separators=(",", ":"))
                    dst.write("\n")
        v = s["xyz"][retain, :, 1:3]
        added = (
            area(v[:, 0, 0], v[:, 0, 1], v[:, 1, 1], v[:, 1, 0]).sum()
            * (spacing(scan) / 10000) ** 2
        )
        yield {
            "scan": scan,
            "selection": label,
            "strips": len(selected),
            "maps": len(maps),
            "longest": max((len(q["sources"]) for q in selected), default=0),
            "seams": len(keys),
            "passing_faces": int(ok.sum()),
            "retained_faces": int(retain.sum()),
            "source_cm2": round(sum(areas[m] for m in maps), 4),
            "bridge_cm2": round(float(added), 6),
        }


def support(file, s, t, cut):
    body = file.read_text()
    data = json.loads(body[body.index("{") : body.rindex("}") + 1])
    join = s["kind"] == "join"
    lookup = {
        (e["left"], e["right"]): e
        for strip in data["strips"]
        for e in strip["edges"]
        if e["left"].startswith("PHerc0139_")
    }
    values = []
    for i in np.flatnonzero(join):
        e = lookup[s["left"][i], s["right"][i]]
        k = s["index"][i]
        if e["rc"][k] != s["address"][i].tolist() or e["probe"] is None:
            raise ValueError("Rebuild the PHerc0139 inspector with --evidence")
        values.append(e["probe"][k])
    probes = np.asarray(values)
    x = t[join, ACROSS]
    for label, mask in (
        ("lower", x < cut),
        ("warning", x >= cut),
        ("missing", ~np.isfinite(x)),
    ):
        selected = probes[mask]
        yield {
            "group": label,
            "total": int(mask.sum()),
            **summarize(selected[:, :3].T),
            "t2_mid": int(selected[:, 3].sum()),
            "t2_same": int(selected[:, 4].sum()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("rolls", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--maps", nargs=2, action="append", required=True)
    parser.add_argument("--probes", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.studies)
    cuts = cutoffs(runs)
    args.out.mkdir(parents=True)
    rows = []
    for scan, path in args.maps:
        docs = [
            json.loads(f.read_text())
            for f in sorted((args.rolls / scan).glob(scan + "_t*.json"))
        ]
        sizes = {
            name: paper(Path(path), scan, name)
            for doc in docs
            for name in doc["sources"]
        }
        rows.extend(compare(scan, docs, *runs[scan], cuts[scan], sizes, args.out))
    save_csv(args.out / "join-ct-screen.csv", rows)
    if args.probes:
        rows = list(support(args.probes, *runs["PHerc0139"], cuts["PHerc0139"]))
        save_csv(args.out / "join-ct-support.csv", rows)


if __name__ == "__main__":
    main()
