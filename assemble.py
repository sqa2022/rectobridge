"""Assemble unordered TIFXYZ patches from the same volume."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from assembly import Contact, Layout, components
from join import attach, boundaries, raster, unique
from mates import correspond, samples, shortlist
from registration import supported
from repair import read_mesh, write_mesh


def discover(grids):
    ids = sorted(grids)
    links = []
    for i, j, _ in shortlist([samples(grids[k], 5) for k in ids]):
        a, b = ids[i], ids[j]
        pairs = correspond(grids[a], grids[b]).astype(float)
        if supported(pairs[:, :2]):
            links.append(Contact(a, b, pairs))
    return links


def paint(layout, node, g):
    valid = g[..., 2] > 0
    uv = np.zeros((*valid.shape, 2))
    uv[valid] = layout.project(node, np.argwhere(valid))
    parity = np.sign(np.linalg.det(layout.poses[node][0]))
    return unique(*raster(uv, g, parity))


def assemble(grids, layout, local=False):
    """Keep the reference exact and grow from the best supported boundary."""
    root = layout.root
    out = grids[root].copy()
    owner = np.where(out[..., 2] > 0, 1, 0).astype("u2")
    labels = [root]
    offset = np.zeros(2, int)
    history = []
    rejected = {}
    eligible = [e for e in layout.links if np.percentile(layout.errors(e), 95) <= 0.75]
    pending = set(grids) - {root}
    while pending:
        votes = {k: 0.0 for k in sorted(pending)}
        for e in eligible:
            if e.a in labels and e.b in pending:
                votes[e.b] += e.support
            if e.b in labels and e.a in pending:
                votes[e.a] += e.support
        for k in sorted(votes, key=votes.get, reverse=True):
            if not votes[k]:
                continue
            q, xyz = paint(layout, k, grids[k])
            try:
                merged, added, shift, _ = attach(
                    out, grids[k].shape[:2], q + offset, xyz, layout.step, local=local
                )
            except ValueError as ex:
                rejected[k] = str(ex)
                continue
            labels.append(k)
            pending.remove(k)
            rejected.pop(k, None)
            new = np.zeros(merged.shape[:2], "u2")
            new[tuple(map(slice, shift, shift + owner.shape))] = owner
            new[added] = len(labels)
            history.append({"source": k, "added": int(added.sum())})
            owner = new
            out = merged
            offset += shift
            break
        else:
            break
    for k in sorted(pending):
        rejected.setdefault(k, "No trusted contact with assembled surface")
    info = {
        "sources": labels,
        "origin_rc": offset.tolist(),
        "steps": history,
        "rejected": rejected,
        "cycle_rejections": [[e.a, e.b] for e in layout.ignored],
        "spacing": layout.step,
    }
    return out, owner, info


def audit(grids, out, owner, info):
    offset = np.array(info["origin_rc"])
    base = grids[info["sources"][0]]
    original = out[tuple(map(slice, offset, offset + base.shape[:2]))]
    valid = base[..., 2] > 0
    if not np.array_equal(original[valid], base[valid]) or not np.array_equal(
        owner > 0, out[:, :, 2] > 0
    ):
        raise ValueError("Reference or provenance changed")
    lengths = []
    for p, q in boundaries(owner > 0, owner > 0):
        mask = owner[p] > owner[q]
        if mask.any():
            lengths.append(np.linalg.norm(out[p][mask] - out[q][mask], axis=1))
    distances = np.concatenate(lengths) if lengths else np.empty(0)
    if (distances < 1).any() or (distances > 3).any():
        raise ValueError("Invalid seam")
    return {
        "nodes": len(grids),
        "used": len(info["sources"]),
        "base": int(valid.sum()),
        "largest": int(max((grid[..., 2] > 0).sum() for grid in grids.values())),
        "vertices": int((owner > 0).sum()),
        "seams": len(distances),
        "low": float(distances.min()) if lengths else None,
        "high": float(distances.max()) if lengths else None,
    }


def solve(grids, links, root=None, step=12, tree_only=False, local=False):
    shapes = {k: v.shape[:2] for k, v in grids.items()}
    layout = Layout(shapes, links, root, step)
    if tree_only:
        layout.links = layout.tree
    result = assemble(grids, layout.fit(), local)
    result[2]["local"] = local
    result[2]["tree_only"] = tree_only
    result[2]["checks"] = audit(grids, *result)
    return result


def best(grids, links):
    """Try a second reference and a finer grid if a coarse fit gets stuck."""
    options = [solve(grids, links)]

    def merit(result):
        checks = result[2]["checks"]
        return checks["vertices"], checks["used"]

    if merit(options[0])[1] < len(grids):
        root = max(sorted(grids), key=lambda k: (grids[k][..., 2] > 0).sum())
        options.append(solve(grids, links, root=root, local=True))
        if max(map(merit, options))[1] < len(grids):
            options.append(solve(grids, links, step=4, local=True))
    return max(options, key=merit)


def write(path, data, meta=None):
    out, owner, info = data
    write_mesh(path, out, meta)
    tifffile.imwrite(path / "source.tif", owner, metadata=None)
    (path / "assembly.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def run(paths, dest):
    if not 2 <= len(paths) <= 128:
        raise ValueError("Pass between 2 and 128 folders")
    grids = {}
    meta = {}
    for path in paths:
        g, m = read_mesh(path)
        if (
            path.name in grids
            or max(g.shape) > 1024
            or min(g.shape[:2]) < 8
            or not (g[..., 2] > 0).any()
        ):
            raise ValueError("Expected distinct names and sides up to 1024")
        for key in ("volume", "volume_id", "volpkg", "voxel_size"):
            if key in m and m[key] != meta.setdefault(key, m[key]):
                raise ValueError(f"Incompatible {key}")
        grids[path.name] = g
    links = discover(grids)
    dest.mkdir(parents=True, exist_ok=False)
    log = []
    used = set()
    for i, (ids, group) in enumerate(components(links)):
        result = best({k: grids[k] for k in ids}, group)
        info = result[2]
        if info["checks"]["used"] > 1:
            write(dest / f"assembly-{i:04d}.tifxyz", result, meta)
        used.update(ids)
        log.append(info)
    report = {"groups": log, "isolated": sorted(set(grids) - used)}
    (dest / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("inputs", nargs="+", type=Path)
    a = cli.parse_args()
    run(a.inputs, a.out)
