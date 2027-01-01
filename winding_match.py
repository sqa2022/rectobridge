"""Find local winding correspondences in level-zero scan coordinates."""

import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from passage_input import sheets
from rim import SCROLLS
from turn_test import reference

# Each query belongs to one slab. References occur in the halo of both
# slabs at a boundary, so a cut through a winding cannot create a gap.
DEPTH = 768
REACH = 54
POINT = np.dtype([("xyz", "3f4"), ("normal", "3i1"), ("turn", "u1")])
QUERY = np.dtype(
    [("xyz", "3f4"), ("normal", "3i1"), ("chart", "u1"), ("address", "u4")]
)
MATCH = np.dtype([("turn", "u1"), ("gap", "?"), ("offset", "f4")])


def normals(g):
    n = np.zeros_like(g)
    v = np.cross(g[2:, 1:-1] - g[:-2, 1:-1], g[1:-1, 2:] - g[1:-1, :-2])
    length = np.linalg.norm(v, axis=-1)
    good = nd.minimum_filter(g[..., 2] > 0, 3)[1:-1, 1:-1] & (length > 1)
    n[1:-1, 1:-1][good] = v[good] / length[good, None]
    return n


def partitions(data, halo=0):
    z = data["xyz"][:, 2]
    if not np.isfinite(z).all() or np.any((z < 0) | (z > 100000)):
        raise ValueError("Bad scan height")
    order = np.argsort(z)
    z = z[order]
    for slab in np.unique(
        np.concatenate(((z - halo) // DEPTH, (z + halo) // DEPTH))
    ).astype(int):
        a, b = np.searchsorted(z, [slab * DEPTH - halo, (slab + 1) * DEPTH + halo])
        yield slab, data[order[a:b]]


def spool(temp, number, grid, *, query=False):
    """Write one UV grid. Only interior nodes can supply reliable tangents."""
    if not 0 <= number < 256:
        raise ValueError("Expected an 8-bit index")
    n = normals(grid)
    live = (grid[..., 2] > 0) if query else (n * n).sum(-1) > 0.9
    p = np.empty(np.count_nonzero(live), QUERY if query else POINT)
    p["xyz"] = grid[live]
    p["normal"] = np.rint(n[live] * 127)
    if query:
        p["address"] = np.flatnonzero(live)
        p["chart"] = number
    else:
        p["turn"] = number
    for slab, part in partitions(p, 0 if query else REACH):
        with (temp / f"{slab}.{'query' if query else 'map'}").open("ab") as f:
            part.tofile(f)


def correspondence(a, b):
    """Use the closest primary tangent plane as a winding anchor."""
    out = np.zeros(len(b), MATCH)
    out["gap"] = True
    if not len(a):
        return out
    r, k = cKDTree(a["xyz"]).query(b["xyz"], distance_upper_bound=REACH, workers=2)
    ok = np.isfinite(r)
    out["gap"] = ~ok
    i = np.flatnonzero(r < 42)
    ref = a[k[i]]
    dr = b["xyz"][i] - ref["xyz"]
    n = ref["normal"].astype("f") / 127
    cosine = (n * b["normal"][i]).sum(1) / 127
    h = (n * dr).sum(1)
    use = (np.abs(h) < 17) & (np.abs(cosine) > 0.75)
    out["turn"][i[use]] = ref["turn"][use]
    out["offset"][i[use]] = (-h * np.sign(cosine))[use]
    return out


def secondary(scan, archive):
    volume, um, *_ = SCROLLS[scan]
    for sheet in sheets([archive], scan, um / 1000):
        if sheet.meta.get("volume_uuid") != volume or not np.isclose(
            sheet.pitch, 72 * um / 1000
        ):
            raise ValueError("Expected a matching Sheetwalk grid at level 2")
        g = sheet.xyz / (um / 1000)
        g[g[..., 2] <= 0] = -1
        yield sheet.name, g


def anchors(scan, primary, kernel):
    """Use existing signed TurnLinks grids, or refine a VOLUTA directory."""
    volume, um, pitch, turns = SCROLLS[scan]
    if primary.is_file():
        key = primary.name.removesuffix("_windings.zip")
        if key.split("_")[0] != scan:
            raise ValueError("Different input scroll")
        for t in sheets([primary], key, um / 1000):
            if t.meta["coordinates"]["volume_uuid"] != volume:
                raise ValueError("Different input volume")
            number = int(t.name[1:])
            grid = t.xyz / (um / 1000)
            grid[grid[..., 2] <= 0] = -1
            if not (grid[..., 2] > 0).any():
                continue
            yield number, t.name, grid, t.pitch / (um / 1000), None
    else:
        for i in turns:
            name = f"{scan}_t{i:03}"
            raw = reference(primary, name)
            raw[~(raw > 0).all(-1)] = -1
            yield i, name, kernel.refine(raw, pitch)[0], pitch / 2, raw[..., 2] > 0


def register(scan, primary, archive, kernel, out):
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        folder = Path(scratch)
        for i, _, g, _, _ in anchors(scan, primary, kernel):
            if not -127 <= i <= 127:
                raise ValueError("Turn outside the correspondence table")
            spool(folder, i + 128, g)
        names = []
        sizes = []
        for i, (name, g) in enumerate(secondary(scan, archive)):
            names.append(name)
            sizes.append(g.shape[:2])
            spool(folder, i, g, query=True)
        links = match(folder, sizes)
    with out.open("xb") as f:
        np.savez(f, **dict(zip(names, links, strict=True)))


def match(temp: Path, shapes):
    out = [np.zeros(s, MATCH) for s in shapes]
    for queries in sorted(temp.glob("*.query")):
        f = queries.with_suffix(".map")
        a = np.fromfile(f, POINT) if f.exists() else np.empty(0, POINT)
        b = np.fromfile(queries, QUERY)
        m = correspondence(a, b)
        # Spooling visits a whole chart at a time.
        edges = np.flatnonzero(np.diff(b["chart"])) + 1
        for index in np.split(np.arange(len(b)), edges):
            if len(index):
                chart = b["chart"][index[0]]
                out[chart].ravel()[b["address"][index]] = m[index]
    return out
