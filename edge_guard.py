"""Check the path of each transition before committing a PHerc0139 extension."""

import argparse
from pathlib import Path

import numpy as np

from height_check import probes
from mates import table
from radial import Patch, area_cm2, connected, credit, save, sheets
from radial_scan import MANIFEST, blocks
from reach import ROOT, TARGET, extend, plan, strips
from reach_check import additions, edges


def sample(left, right, cache):
    """Compare the seam with two displaced paths in original-resolution M7."""
    t = np.linspace(0, 1, 11)[None, :, None]
    xyz = (left[:, None] * (1 - t) + right[:, None] * t).reshape(-1, 3)
    unit = xyz - [TARGET.cx, TARGET.cy, 0]
    unit[:, 2] = 0
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    values = probes(xyz, unit, cache, blocks(MANIFEST), 1)
    return values.reshape(3, -1, 11)


def accept(values):
    if values.ndim != 3 or values.shape[0] != 3 or values.shape[2] != 11:
        raise ValueError("Expected three paths with eleven samples per edge")
    seen = (values >= 0).all(axis=(0, 2))
    strong = (values > 0).sum(axis=2) >= 9
    return seen, seen & strong[0] & ~strong[1:].any(axis=0)


def seam(base, full):
    old, new = additions(base, full)
    ids = np.arange(old.size).reshape(old.shape)
    pairs = list(edges(old, new, ids))
    if not pairs:
        return np.empty((2, 0), int)
    return np.concatenate(pairs, axis=1)


def prune(base, full, endpoints, votes):
    """Remove only new vertices, then keep the face-connected component of the base."""
    _, b = endpoints
    r = full.radius.copy()
    r.ravel()[b[~votes]] = 0
    offset = base.row - full.row, base.column - full.column
    j = int(np.flatnonzero(base.radius)[0])
    seed = np.add(offset, np.unravel_index(j, base.radius.shape))
    for y, x, values in connected(np.where(r > 0, r, np.nan)):
        i, j = seed - [y, x]
        if 0 <= i < len(values) and 0 <= j < values.shape[1] and values[i, j]:
            patch = Patch(full.row + y, full.column + x, values.astype("u2"))
            additions(base, patch)
            active = np.zeros_like(r, bool)
            active[y : y + len(values), x : x + values.shape[1]] = values > 0
            kept = active.ravel()[b]
            if (kept & ~votes).any() or len(seam(base, patch)[0]) != kept.sum():
                raise ValueError("Unverified edge survived")
            return patch, kept
    raise ValueError("No complete faces remain")


def windings(points, library, folder):
    from radial_audit import Distances, refs
    from seam_audit import evidence

    distances = []
    with Distances(library, points.reshape(-1, 3), limit=8) as index:
        for name, mesh in refs(folder):
            index.reset()
            index.update(mesh, name)
            distances.append(index.d2.reshape(-1, 2))
    return evidence(np.stack(distances, axis=-1))


def run(archive, cache, out, folder=None, library=None):
    anchors = list(strips(ROOT / "radial-scan.zip", ROOT / "roll-strips.csv"))
    donors, _ = plan(anchors, archive)
    cases, coords = [], []
    for i, base in enumerate(anchors):
        parts = [p for _, _, p in sorted(donors[i], reverse=True)]
        full = extend(base, parts)
        ids = seam(base, full)
        cases.append((base, full, ids))
        coords.append(full.xyz(TARGET).reshape(-1, 3)[ids.T])
    points = np.concatenate(coords)
    if not len(points):
        raise ValueError("No crossings to check")
    print(len(points), "crossings", flush=True)
    values = sample(points[:, 0], points[:, 1], cache)
    seen, passed = accept(values)
    print(int(seen.sum()), "with complete probes", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    cursor = 0
    results, kept, rows = [], [], []
    for i, (base, full, ids) in enumerate(cases):
        sel = slice(cursor, cursor + ids.shape[1])
        cursor = sel.stop
        patch, use = prune(base, full, ids, passed[sel])
        area = area_cm2(patch.xyz(TARGET))
        results.append((patch, area))
        kept.append(use)
        rows.append(
            {
                "strip": i,
                "original": int(np.count_nonzero(base.radius)),
                "extended": int(np.count_nonzero(full.radius)),
                "after": int(np.count_nonzero(patch.radius)),
                "cm2": area,
                "edges": len(use),
                "seen": int(seen[sel].sum()),
                "passed": int(passed[sel].sum()),
                "kept": int(use.sum()),
            }
        )
    source = credit()
    source["changes"] += (
        " Joined native and mixed sweeps with original-scale path checks."
    )
    save(out / "guarded.zip", TARGET, results, source, multi_turn=True)
    saved = sheets(out / "guarded.zip", allow_strips=True)
    for (grid, _, actual), (expected, _) in zip(saved, results, strict=True):
        if grid != TARGET or (actual.row, actual.column) != (
            expected.row,
            expected.column,
        ):
            raise ValueError("Strip frame changed in archive")
        np.testing.assert_array_equal(actual.radius, expected.radius)
    table(out / "strips.csv", rows)
    if folder is not None:
        # References only enter after the archive is closed.
        flags = windings(points, library, folder)
        checks = []
        for label, group in (
            ("before", np.ones(len(points), bool)),
            ("observed", seen),
            ("kept", np.concatenate(kept)),
        ):
            stats = {"selection": label, "edges": int(group.sum())}
            stats.update({k: int(v[group].sum()) for k, v in flags.items()})
            checks.append(stats)
            print(stats, flush=True)
        table(out / "winding-check.csv", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cache", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--refs", type=Path)
    cli.add_argument("--library", type=Path)
    args = cli.parse_args()
    if bool(args.refs) != bool(args.library):
        cli.error("Use --refs with --library")
    run(args.archive, args.cache, args.out, args.refs, args.library)
