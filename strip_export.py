"""Export an editable run of windings, with reversible seam decisions."""

import argparse
import hashlib
import itertools
import json
import uuid
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from passage_input import faces, sheets
from repair import read_mesh, write_mesh
from strip_cut import cut


def route(root, first=None, last=None):
    record = json.loads((root / "strip.json").read_bytes())
    edges = {e["left"]: e for e in record["links"]}
    if first is None:
        starts = edges.keys() - {e["right"] for e in edges.values()}
        if not starts:
            raise ValueError("No open paths")
        return max((route(root, k) for k in sorted(starts)), key=len)
    if first not in record["maps"]:
        raise ValueError("Unknown starting grid")
    names = [first]
    while names[-1] in edges and names[-1] != last:
        name = edges[names[-1]]["right"]
        if name in names:
            raise ValueError("Cycle in strip")
        names.append(name)
    if last is not None and names[-1] != last:
        raise ValueError("End is not reachable from start")
    return names


def select(root, source, names):
    data = json.loads((root / "strip.json").read_bytes())
    links = {(e["left"], e["right"]): e for e in data["links"]}
    maps = {s.name: s for s in source if s.name in names}
    parts = [maps[k] for k in names]
    cuts = []
    for a, b in itertools.pairwise(parts):
        e = links[a.name, b.name]
        path = (root / e["coords"]).resolve()
        if path.parent != root.resolve():
            raise ValueError("Invalid contact file")
        cuts.append(cut(a.xyz, b.xyz, a.pitch, np.load(path)))
    return parts, cuts


def layout(parts, cuts):
    """Retain source vertices. Break unsupported runs by omitting boundary points."""
    starts = [0] + [c.b for c in cuts]
    stops = [c.a + 1 for c in cuts] + [parts[-1].xyz.shape[1]]
    widths = np.subtract(stops, starts)
    if np.any(widths < 2):
        raise ValueError("Cuts collide. Reject one of the two seams.")
    offsets = np.cumsum([0] + [-c.shift for c in cuts])
    offsets -= offsets.min()
    height = max(y + len(s.xyz) for y, s in zip(offsets, parts))
    grid = np.full((height, widths.sum(), 3), -1, dtype=np.float32)
    plan = []
    x = 0
    for k, s in enumerate(parts):
        y = int(offsets[k])
        w = int(widths[k])
        tile = grid[y : y + len(s.xyz), x : x + w]
        p = s.xyz[:, starts[k] : stops[k]]
        np.divide(p, s.voxel, out=tile, where=p[:, :, 2:] > 0)
        if k < len(cuts):
            keep = np.zeros(len(tile), bool)
            keep[cuts[k].rows] = True
            tile[~keep, -1] = -1
        plan.append(
            {"map": s.name, "row": y, "column": x, "start": starts[k], "width": w}
        )
        x += w
    return grid, plan


def inspect_strip(xyz, plan, step):
    """Measure one face-connected component across the exported geometry."""
    areas = faces(xyz, step)
    ids, _ = label(areas > 0)
    sizes = np.bincount(ids.ravel(), weights=areas.ravel())
    largest = int(sizes.argmax())
    counts = []
    crossed = {}
    for item in plan[1:]:
        edge = ids[:, item["column"] - 1]
        counts.append(int(np.count_nonzero(edge)))
        for k in np.unique(edge[edge > 0]):
            crossed[int(k)] = crossed.get(int(k), 0) + 1
    return {
        "seam_quads": counts,
        "connected_seams": max(crossed.values(), default=0),
        "largest_seams": crossed.get(largest, 0),
        "largest_voxels2": float(sizes[largest]),
        "total_voxels2": float(sizes.sum()),
    }


def save(folder, parts, cuts):
    grid, plan = layout(parts, cuts)
    s = parts[0]
    write_mesh(folder, grid, s.meta, scale=s.meta["scale"][0])
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_bytes())
    meta["uuid"] = str(uuid.uuid4())
    meta["name"] = folder.name
    for key in ("scale_factor", "volume_uuid", "voxel_size_um", "scroll"):
        if key in s.meta:
            meta[key] = s.meta[key]
    meta_file.write_text(json.dumps(meta, indent=2) + "\n")
    check, info = read_mesh(folder, native=False)
    if not np.array_equal(grid, check) or info != meta:
        raise ValueError("TIFXYZ readback failed")
    del check
    stats = inspect_strip(grid, plan, s.pitch / s.voxel)
    if 0 in stats["seam_quads"]:
        raise ValueError("Missing seam in export")
    return dict(folder=folder.name, voxel_mm=s.voxel, tiles=plan, **stats)


def export(out, parts, cuts, reject, hashes):
    """A rejected seam restores both original margins and splits the route."""
    reject = set(reject)
    if not reject.issubset({s.name for s in parts[:-1]}):
        raise ValueError("Rejected seam must name its left winding")
    out.mkdir(parents=True, exist_ok=False)
    results = []
    first = 0
    for i in range(len(parts)):
        if i < len(cuts) and cuts[i] and parts[i].name not in reject:
            continue
        dest = out / (out.name + "-" + str(len(results) + 1))
        results.append(save(dest, parts[first : i + 1], cuts[first:i]))
        first = i + 1
    record = {"sources": hashes, "rejected": sorted(reject), "segments": results}
    (out / "layout.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def hashes(paths):
    result = {}
    for path in paths:
        with path.open("rb") as f:
            result[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan")
    p.add_argument("unit", type=float, help="Level-zero voxel size in microns")
    p.add_argument("strip", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--first")
    p.add_argument("--last")
    p.add_argument(
        "--reject", action="append", default=[], help="Split after this winding"
    )
    args = p.parse_args()
    if args.last and not args.first:
        p.error("--last requires --first")
    names = route(args.strip, args.first, args.last)
    source = sheets(args.archives, args.scan, args.unit / 1000)
    digests = hashes(args.archives)
    parts, cuts = select(args.strip, source, names)
    result = export(args.out, parts, cuts, args.reject, digests)
    if hashes(args.archives) != digests:
        raise ValueError("Source archive changed")
    for record in result["segments"]:
        print(record["folder"], len(record["tiles"]), record["connected_seams"])


if __name__ == "__main__":
    main()
