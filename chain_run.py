"""Put an unordered complete set of PHerc0139 t2 turns on continuous TIFXYZ grids."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from windingjoin.geometry import grid

from chain_check import audit, source_error
from mates import table
from radial import Grid, area_cm2, credit
from repair import read_mesh, write_mesh
from turn_chain import assemble, guard, link, order, patch, spacing

SCAN = Grid(0)
CENTER = (SCAN.cx, SCAN.cy)
TURNS = tuple(f"0139_w{i:03}" for i in range(59, 22, -1))
NEIGHBOURS = set(itertools.pairwise(TURNS))


def groups(grids, joins, core_library=None):
    start = 0
    seq, votes, radius = order(grids, CENTER)
    ordered = [grids[i] for i in seq]
    links = []
    for k, (a, b, vote) in enumerate(
        zip(ordered[:-1], ordered[1:], votes, strict=True)
    ):
        ratio = spacing(radius, k, k + 1)
        row = {
            "left": a.name,
            "right": b.name,
            "outer_fraction": round(float(vote), 6),
            "spacing_ratio": None if ratio is None else round(ratio, 6),
            "reason": "",
            "anchors": 0,
            "rows": 0,
            "edges": 0,
        }
        joins.append(row)
        try:
            guard(vote, ratio)
            if core_library is None:
                if (a.name, b.name) not in NEIGHBOURS:
                    raise patch.JoinRejected("Not consecutive in the registration list")
            else:
                from chain_core import corroborate

                corroborate(a, b, vote, core_library)
            seam = link(a, b)
        except patch.JoinRejected as exc:
            row["reason"] = str(exc)
            if links:
                yield ordered[start : k + 1], links, joins[start:k]
            start = k + 1
            links = []
        else:
            row["anchors"] = seam.count
            links.append(seam)
    if links:
        yield ordered[start:], links, joins[start:]


def save(folder, grids, links, joins):
    xyz, owner, rc, origins = assemble(grids, links)
    contacts = list(audit(xyz, owner, rc, origins, links))
    source_error(xyz, owner, rc, grids)
    write_mesh(folder, xyz, scale=1 / grids[0].step)
    np.savez_compressed(folder / "source.npz", rc=rc, owner=owner, origins=origins)
    info = credit()
    info.update(
        changes="Rank t2 turns by radius, warp overlaps, cut seams, keep connected faces.",
        sources=[g.name for g in grids],
        axis_order="row,column",
        owner="zero for a hole, otherwise one-based source index",
        voxel_um=SCAN.voxel_um,
    )
    (folder / "source.json").write_text(json.dumps(info, indent=2) + "\n")
    check, _ = read_mesh(folder, native=False)
    if not np.array_equal(check, xyz):
        raise ValueError("TIFXYZ readback differs")
    with np.load(folder / "source.npz", allow_pickle=False) as data:
        for name, target in (("owner", owner), ("rc", rc), ("origins", origins)):
            if not np.array_equal(data[name], target, equal_nan=True):
                raise ValueError("Stored addresses differ")
        diff = source_error(check, data["owner"], data["rc"], grids)
    for row, (n, left, right) in zip(joins, contacts, strict=True):
        row.update(rows=n, edges=len(left))
    used = rc[owner != 0]
    result = {
        "first": grids[0].name,
        "last": grids[-1].name,
        "maps": len(grids),
        "height": len(owner),
        "width": owner.shape[1],
        "nodes": len(used),
        "original": int((used == np.rint(used)).all(axis=1).sum()),
        "cm2": round(area_cm2(check, SCAN.voxel_um), 6),
        "source_error": diff,
    }
    return result, contacts


def run(sources, folder, core_library=None):
    if len(sources) < 4 or len(sources) > 37:
        raise ValueError("Provide 4 to 37 original PHerc0139 t2 maps")
    names = {src.name for src in sources}
    if len(names) != len(sources) or not names.issubset(TURNS):
        raise ValueError("Use distinct 0139_w023 through 0139_w059 folders")
    grids = [grid(src, SCAN.voxel_um, columns=1) for src in sources]
    folder.mkdir(exist_ok=False, parents=True)
    joins = []
    strips = []
    for group, links, rows in groups(grids, joins, core_library):
        name = f"strip-{len(strips):02}"
        info, _ = save(folder / name, group, links, rows)
        strips.append(info)
        print(info, flush=True)
    table(folder / "seams.csv", joins)
    if strips:
        table(folder / "strips.csv", strips)
    return strips, joins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument(
        "--core-library",
        type=Path,
        help="Use only geometry to check neighbours, including full interior distances",
    )
    args = parser.parse_args()
    run(args.sources, args.output, args.core_library)
