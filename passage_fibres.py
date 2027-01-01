"""Place hand-traced fibres on the original grid cells, before any joins."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from passage_input import faces, sheets
from radial_audit import Distances

# A 16-unit index cell spans 0.4 mm. All reported distances use mm.
BIN_UNIT = 0.025


def lines(path):
    query = """SELECT o.uuid, o.geometry_manifest FROM objects o
               JOIN fibers f ON f.object_id = o.id
               WHERE o.kind = 'fiber' AND o.state = 0 ORDER BY o.id"""
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for uid, manifest in db.execute(query):
            points = json.loads(manifest)["arrays"]["line_points"]
            dtype = np.dtype(points["dtype"])
            if dtype.kind != "f" or dtype.itemsize not in (4, 8):
                raise ValueError("Unexpected point type")
            data = []
            for i, key in enumerate(points["chunks"]):
                row = db.execute(
                    "SELECT data FROM geometry_chunks WHERE hash=?",
                    (bytes.fromhex(key),),
                ).fetchone()
                if not row:
                    row = db.execute(
                        """SELECT data FROM geometry_current_chunks
                           WHERE object_uuid=? AND array_name='line_points'
                           AND chunk_index=? AND hash=?""",
                        (uid, i, bytes.fromhex(key)),
                    ).fetchone()
                if not row:
                    raise ValueError("Missing line geometry")
                data.append(row[0])
            p = np.frombuffer(b"".join(data), dtype).reshape(points["shape"])
            if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
                raise ValueError("Invalid fibre")
            yield p


def trace(line):
    """Uniform arc-length samples no more than 32 native voxels apart."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if s[-1] <= 0:
        return np.empty((0, 3)), 0
    unique = np.r_[True, np.diff(s) > 0]
    n = int(np.ceil(s[-1] / 32))
    u = np.linspace(0, s[-1], n + 1)
    return np.column_stack(
        [np.interp(u, s[unique], axis[unique]) for axis in line.T]
    ), s[-1] / n


def fibres(path, unit):
    groups = [trace(line) for line in lines(path)]
    if not groups or any(len(p) < 2 for p, _ in groups):
        raise ValueError("Missing or empty fibre")
    xyz = np.vstack([p for p, _ in groups]) * unit
    lengths = np.array([len(p) for p, _ in groups])
    steps = np.array([size for _, size in groups]) * unit
    return xyz, lengths, steps


def locate(db, unit, lib, surfaces, out):
    xyz, counts, steps = fibres(db, unit)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "lengths.npz", counts=counts, steps=steps)
    with Distances(lib, xyz / BIN_UNIT, limit=0.084 / BIN_UNIT) as query:
        for s in surfaces:
            area = faces(s.xyz, s.pitch)
            query.cells(s.xyz / BIN_UNIT, area > 0)
            idx = np.flatnonzero(query.nearest >= 0)
            y, x = np.divmod(query.nearest[idx], area.shape[1])
            np.savez(
                out / (s.name + ".npz"),
                i=idx.astype(np.int32),
                y=y,
                x=x,
                mm=(np.sqrt(query.d2[idx]) * BIN_UNIT).astype(np.float32),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan")
    p.add_argument("unit", type=float, help="Native voxel size in microns")
    for arg in ("lib", "db", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    args = p.parse_args()
    voxel = args.unit / 1000
    locate(args.db, voxel, args.lib, sheets(args.archives, args.scan, voxel), args.out)
