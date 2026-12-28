"""Recheck every Winding Join request and its source positions on original grids."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mates import table
from overlap_inputs import ARCHIVES, neighbours
from radial import credit
from repair import read_mesh, write_mesh
from scipy.ndimage import map_coordinates
from windingjoin import geometry, patch
from window_align import attempt


def verify(mesh, owner, rc, uv, left, right):
    """Reconstruct every node without the solver's interpolation routines."""
    error = 0.0
    if owner.shape != mesh.shape[:2] or not np.isin(owner, [0, 1, 2]).all():
        raise ValueError("Invalid source labels")
    for label, source, coords in ((1, left, rc), (2, right, uv)):
        keep = owner == label
        supplied = coords[keep].T
        if (
            not keep.any()
            or not np.isfinite(supplied).all()
            or (supplied < 0).any()
            or (supplied.T > np.array(source.ok.shape) - 1).any()
        ):
            raise ValueError("Missing or out-of-bounds source coordinates")
        if label == 1:
            if not np.all(supplied == np.rint(supplied)):
                raise ValueError("Nonintegral left coordinate")
            ref = source.xyz[tuple(supplied.astype(int))]
        else:
            ref = np.column_stack(
                [
                    map_coordinates(
                        source.xyz[..., i],
                        supplied,
                        order=1,
                        cval=np.nan,
                        prefilter=False,
                    )
                    for i in range(3)
                ]
            )
        delta = np.linalg.norm(ref - mesh[keep], axis=1)
        if not np.isfinite(delta).all() or delta.max() > 0.003:
            raise ValueError("Source coordinates do not reconstruct surface")
        error = max(error, float(delta.max()))
    return error


def export(folder, result, left, right, code, row):
    """Save a native grid and its two surface addresses in original TIFF order."""
    xyz, owner, rc, uv, path, metrics = result
    verify(xyz, owner, rc, uv, left, right)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = np.where((owner != 0)[..., None], xyz, -1).astype("f")
    write_mesh(folder / "mesh", mesh, scale=1 / left.step)
    source_rc = np.full_like(rc, np.nan)
    for k, g, points in ((1, left, rc), (2, right, uv)):
        keep = owner == k
        source_rc[keep] = points[keep]
        for axis, sign in enumerate(g.sense):
            if sign < 0:
                source_rc[..., axis][keep] = (
                    g.ok.shape[axis] - 1 - source_rc[..., axis][keep]
                )
    np.savez_compressed(folder / "source.npz", rc=source_rc, owner=owner, cut=path)
    info = credit()
    info.update(
        scan="PHerc" + code,
        changes="Local surface transfer from two Sheetwalk windings",
        release="https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0",
        left=left.name,
        right=right.name,
        right_display_row=float(row),
        pitch_mm=left.mm,
        owners=["gap", "left", "right"],
        axis_order="row,column",
        nodes=metrics[0],
    )
    (folder / "source.json").write_text(json.dumps(info, indent=2) + "\n")
    saved, _ = read_mesh(folder / "mesh", native=False)
    if not np.array_equal(saved, mesh):
        raise ValueError("TIFXYZ round trip differs")
    with np.load(folder / "source.npz", allow_pickle=False) as z:
        if not np.array_equal(z["owner"], owner) or not np.array_equal(
            z["rc"], source_rc, equal_nan=True
        ):
            raise ValueError("Stored addresses differ")
        # Decode from the original TIFF orientation, including flipped axes.
        decoded = z["rc"]
        for k, grid in ((1, left), (2, right)):
            take = owner == k
            rev = np.array(grid.sense) < 0
            decoded[take] = np.where(
                rev, np.array(grid.ok.shape) - 1 - decoded[take], decoded[take]
            )
        return verify(saved, z["owner"], decoded, decoded, left, right)


def check(code, root, checkout, cache, example=None, roundtrip=False):
    layout = json.loads((checkout / "results" / code / "layout.json").read_text())
    with (checkout / "examples" / "placement.csv").open() as f:
        eligible = {
            r["pair"]: r
            for r in csv.DictReader(f)
            if r["scroll"] == code and r["eligible"] == "True"
        }
    with (checkout / "results" / code / "windows.csv").open() as f:
        requests = {
            (r["pair"], int(r["percentile"])): int(r["row"]) for r in csv.DictReader(f)
        }
    with np.load(cache, allow_pickle=False) as z:
        for left, right in neighbours(root, code, layout, geometry):
            key = left.name + "-" + right.name
            if key not in eligible:
                continue
            ref = eligible[key]
            anchors = z[key]
            if len(anchors) != int(ref["matches"]) or not np.isclose(
                float(z["mm"]), left.mm
            ):
                raise ValueError("Mismatched anchor archive")
            rows = np.percentile(
                np.unique(anchors[:, 0]), [25, 50, 75], method="nearest"
            )
            for k, y in enumerate(rows):
                pct = 25 * (k + 1)
                if y != requests.pop((key, pct)):
                    raise ValueError("Unexpected request")
                classic = ref["classic_accept"][k]
                quad = ref["quadratic_accept"][k]
                row = {
                    "scroll": code,
                    "pair": key,
                    "percentile": pct,
                    "classic": classic,
                    "quadratic": quad,
                }
                try:
                    result = attempt(left, right, float(y), anchors)
                except patch.JoinRejected as exc:
                    values = [0] * 6
                    error = 0.0
                    row.update(accepted=0, reason=str(exc))
                else:
                    error = verify(*result[:4], left, right)
                    values = result[-1]
                    row.update(accepted=1, reason="")
                    if example and quad == "N":
                        error = max(
                            error, export(example, result, left, right, code, y)
                        )
                        example = None
                    elif roundtrip:
                        with TemporaryDirectory(dir=cache.parent) as temp:
                            error = max(
                                error,
                                export(
                                    Path(temp) / "joined", result, left, right, code, y
                                ),
                            )
                row["max_source_error"] = round(error, 7)
                for tag, value in zip(
                    (
                        "nodes",
                        "rows",
                        "edges",
                        "max_step_gap",
                        "normal_gap",
                        "median_step_gap",
                    ),
                    values,
                    strict=True,
                ):
                    row[tag] = round(value, 7)
                yield row
    if requests:
        raise ValueError("Some requests were skipped")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("code", choices=ARCHIVES)
    for key in ("root", "checkout", "cache", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--example", type=Path)
    cli.add_argument(
        "--roundtrip",
        action="store_true",
        help="Export and read back every accepted window, one at a time",
    )
    a = cli.parse_args()
    rows = list(check(a.code, a.root, a.checkout, a.cache, a.example, a.roundtrip))
    table(a.out, sorted(rows, key=lambda r: (r["pair"], r["percentile"])))
    print(
        a.code,
        len(rows),
        sum(r["accepted"] for r in rows),
        sum(r["nodes"] for r in rows),
        flush=True,
    )
