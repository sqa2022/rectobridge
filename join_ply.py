"""Stream a strip to binary PLY with point addresses on the original turn maps."""

import json
from pathlib import Path

import numpy as np
import tifffile

from rim import SCROLLS
from selvage import largest_sheet, margin
from turn_test import reference

VERTEX = np.dtype(
    [("xyz", "<f4", 3), ("source", "<u2"), ("rc", "<u2", 2), ("mark", "u1")]
)
FACE = np.dtype([("size", "u1"), ("ids", "<i4", 4)])


def chart(root, name):
    xyz = reference(root, name)
    mark = tifffile.imread(root / name / "mark.tif")
    if (
        xyz.shape != (*mark.shape, 3)
        or mark.ndim != 2
        or min(mark.shape) < 3
        or max(mark.shape) > 65535
    ):
        raise ValueError("Invalid source map")
    return xyz, mark, largest_sheet(xyz)


def nodes(faces):
    h, w = faces.shape
    used = np.zeros((h + 1, w + 1), bool)
    for i in (0, 1):
        for j in (0, 1):
            used[i : i + h, j : j + w] |= faces
    return used


def header(names, nv, nf):
    if nv >= 2**31:
        raise ValueError("Split the strip before exporting to int32 PLY")
    sources = "".join(f"comment source {i} {name}\n" for i, name in enumerate(names))
    return f"""ply
format binary_little_endian 1.0
comment RectoBridge Join. VOLUTA by AndreasHad04, CC BY-NC 4.0. Coordinates in native voxels.
{sources}element vertex {nv}
property float x
property float y
property float z
property ushort source
property ushort row
property ushort col
property uchar mark
element face {nf}
property list uchar int vertex_indices
end_header
""".encode("ascii")


def layout(doc):
    scroll = doc["scroll"]
    scan, _, step, turns = SCROLLS[scroll]
    names = doc["sources"]
    if (
        doc["scan"] != scan
        or len(names) < 2
        or len(set(names)) != len(names)
        or not set(names) <= {f"{scroll}_t{i:03}" for i in turns}
    ):
        raise ValueError("Use distinct registered maps of one scan")
    seams = [np.asarray(x, dtype=np.int64) for x in doc["bridges"]]
    if len(seams) != len(names) - 1 or any(
        s.ndim != 2 or s.shape[1] != 4 or len(s) < 8 or (s < 0).any() for s in seams
    ):
        raise ValueError("Incomplete seam addresses")
    return names, seams, step


def edge_ids(indices, rc):
    r, c = rc.T
    if (r >= len(indices) - 1).any() or (c >= indices.shape[1]).any():
        raise ValueError("Seam outside source map")
    out = indices[r, c], indices[r + 1, c]
    if np.min(out) < 0:
        raise ValueError("Seam leaves its connected chart")
    return out


def put_faces(f, corners):
    group = np.empty(len(corners[0]), dtype=FACE)
    group["size"] = 4
    group["ids"] = np.column_stack(corners)
    group.tofile(f)


def write_strip(root, doc, out):
    names, seams, _ = layout(doc)
    nv = sum(doc["vertices"])
    nf = sum(doc["faces"]) + sum(map(len, seams))
    start = header(names, nv, nf)
    offset = 0
    left = None
    tail = len(start) + nv * VERTEX.itemsize
    with out.open("xb") as f:
        f.write(start)
        for i, name in enumerate(names):
            xyz, mark, faces = chart(root, name)
            used = nodes(faces)
            n = int(used.sum())
            if not n or n != doc["vertices"][i] or faces.sum() != doc["faces"][i]:
                raise ValueError("Source inventory changed")
            idx = np.full(used.shape, -1, np.int32)
            idx[used] = np.arange(offset, offset + n, dtype=np.int32)
            v = np.empty(n, dtype=VERTEX)
            v["xyz"], v["mark"], v["source"] = xyz[used], mark[used], i
            v["rc"] = np.column_stack(np.nonzero(used))
            f.seek(len(start) + offset * VERTEX.itemsize)
            v.tofile(f)
            f.seek(tail)
            r, c = np.nonzero(faces)
            put_faces(f, (idx[r, c], idx[r, c + 1], idx[r + 1, c + 1], idx[r + 1, c]))
            if i:
                right = edge_ids(idx, seams[i - 1][:, 2:])
                put_faces(f, (left[0], right[0], right[1], left[1]))
            if i < len(seams):
                left = edge_ids(idx, seams[i][:, :2])
            tail = f.tell()
            offset += n
        if tail != len(start) + nv * VERTEX.itemsize + nf * FACE.itemsize:
            raise ValueError("Incomplete PLY")
    return len(start), nv, nf


def check_strip(root, doc, path):
    """Replay a saved file against fresh source reads, including all interior faces."""
    names, seams, step = layout(doc)
    nv = sum(doc["vertices"])
    nf = sum(doc["faces"]) + sum(map(len, seams))
    start = header(names, nv, nf)
    with path.open("rb") as f:
        if f.read(len(start)) != start:
            raise ValueError("Header differs")
        vertices = np.memmap(f, mode="r", dtype=VERTEX, offset=len(start), shape=nv)
        f.seek(len(start) + nv * VERTEX.itemsize)
        base = 0
        prev = None
        for i, name in enumerate(names):
            xyz, mark, paper = chart(root, name)
            used = nodes(paper)
            n = int(used.sum())
            v = vertices[base : base + n]
            if not (
                np.all(v["source"] == i)
                and np.array_equal(v["rc"], np.argwhere(used))
                and np.array_equal(v["xyz"], xyz[used])
                and np.array_equal(v["mark"], mark[used])
            ):
                raise ValueError("Vertex address or position mismatch")
            q = np.fromfile(f, dtype=FACE, count=int(paper.sum()))
            ids = q["ids"]
            if (
                len(ids) != paper.sum()
                or (q["size"] != 4).any()
                or ids.min() < base
                or ids.max() >= base + n
            ):
                raise ValueError("Invalid source face")
            origin = np.argwhere(paper)
            for j, delta in enumerate([(0, 0), (0, 1), (1, 1), (1, 0)]):
                if not np.array_equal(v["rc"][ids[:, j] - base], origin + delta):
                    raise ValueError("Wrong interior connectivity")
            if i:
                s = seams[i - 1]
                q = np.fromfile(f, dtype=FACE, count=len(s))
                ids = q["ids"]
                if (
                    len(q) != len(s)
                    or (q["size"] != 4).any()
                    or ids.min() < 0
                    or ids.max() >= nv
                ):
                    raise ValueError("Invalid seam face")
                z = vertices[ids]
                if (z["source"] != [i - 1, i, i, i - 1]).any() or (
                    z["mark"] != 1
                ).any():
                    raise ValueError("Unsupported crossing")
                addresses = s[:, [0, 2, 2, 0]] + np.array([0, 0, 1, 1])
                if not np.array_equal(
                    z["rc"][:, :, 0], addresses
                ) or not np.array_equal(z["rc"][:, :, 1], s[:, [1, 3, 3, 1]]):
                    raise ValueError("Wrong crossing addresses")
                check_bridge(prev, margin(xyz, mark == 1, paper, step, -1), s)
            prev = margin(xyz, mark == 1, paper, step, 1)
            base += n
        if base != nv or f.read(1):
            raise ValueError("Wrong file size")
    return nv, nf


def check_bridge(a, b, rc):
    """Check ordered, exposed, non-branching rows and both sides of each bridge."""
    from selvage import facing, monotone

    i, j, _, _ = facing(a, b)
    accepted = set(zip(a.row[i], a.col[i], b.row[j], b.col[j], strict=True))
    if not all(tuple(row) in accepted for row in rc):
        raise ValueError("Bridge did not pass geometry checks")
    if np.ptp(rc[:, ::2], axis=0).min() < 15 or not np.array_equal(
        monotone(rc, np.zeros(len(rc))), np.arange(len(rc))
    ):
        raise ValueError("Crossing or repeated rows")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("recipe", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    recipe = json.loads(args.recipe.read_text())
    write_strip(args.sources, recipe, args.output)
    print(check_strip(args.sources, recipe, args.output))
