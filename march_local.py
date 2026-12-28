"""Follow local sheets from an automatic lattice of cross-section peaks."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc

from radial import area_cm2, credit
from repair import write_mesh
from slab import Sheet, save
from stagger import shift
from survey import ROOT, checksums, volume


def launches(v, stride=10, offset=8):
    """One launch for each bounded run up to 20 native voxels thick."""
    if not 1 <= stride or offset < 2 or offset % 2:
        raise ValueError("Use an even offset with room for a seed neighbourhood")
    samples = v[offset : -2 : 2 * stride, offset : -2 : 2 * stride]
    runs = np.diff(
        np.pad((samples > 0).astype("i1"), ((0, 0), (0, 0), (1, 1))), axis=-1
    )
    z, c, a = np.nonzero(runs == 1)
    b = np.nonzero(runs == -1)[2]
    keep = (a > 0) & (b < v.shape[2]) & (b - a <= 5)
    sites = np.column_stack(
        (offset + 2 * z * stride, offset + 2 * c * stride, a + b - 1)
    )
    return sites[keep].astype("i4")


class March:
    def __init__(self, library):
        self.lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        ptr = ct.c_void_p
        self.lib.march.argtypes = [
            ptr,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ptr,
            ct.c_int,
            ct.c_int,
            ptr,
            ptr,
        ]
        self.lib.march.restype = ct.c_int

    def batch(self, v, sites, radius):
        if (
            v.ndim != 3
            or v.dtype != np.uint8
            or not v.flags.c_contiguous
            or not all(8 <= a <= 4096 for a in v.shape)
        ):
            raise ValueError("Expected a contiguous uint8 mask")
        if not (
            2 <= radius <= 50
            and sites.ndim == 2
            and sites.shape[1] == 3
            and 1 <= len(sites) <= 1024
        ):
            raise ValueError("Invalid chart size or seeds")
        points = np.ascontiguousarray(sites, dtype="i4")
        side = 2 * radius + 1
        grids = np.zeros((len(points), side, side), "f")
        counts = np.zeros((len(points), 5), "i4")
        if not self.lib.march(
            v.ctypes.data,
            *v.shape,
            points.ctypes.data,
            len(points),
            radius,
            grids.ctypes.data,
            counts.ctypes.data,
        ):
            raise ValueError("Invalid launch or allocation failure")
        return grids, counts

    def skin(self, v, seeds, grids, center):
        """Adjust broad launches on a private copy. Return one grid per launch."""
        f = self.lib.inner_skin
        num, ptr = ct.c_int, ct.c_void_p
        f.argtypes = [ptr, num, num, num, num, num, ct.c_float, num, num, ptr, ptr]
        f.restype = num
        if v.ndim != 3 or v.dtype != np.uint8 or not v.flags.c_contiguous:
            raise ValueError("Expected a contiguous uint8 mask")
        if (
            grids.ndim != 3
            or grids.shape[1] != grids.shape[2]
            or seeds.shape != (len(grids), 3)
            or not len(seeds)
            or np.any(seeds[:, :2] != seeds[0, :2])
        ):
            raise ValueError("Expected one launch stack")
        out = np.array(grids, dtype="f4", order="C", copy=True)
        moved = np.zeros(len(out), "u1")
        if not f(
            v.ctypes.data,
            *v.shape,
            *map(int, seeds[0, :2]),
            float(center),
            out.shape[1],
            len(out),
            out.ctypes.data,
            moved.ctypes.data,
        ):
            raise ValueError("Invalid mask, launch, centre or depths")
        return out, moved.astype(bool)


def crop(axis, site, d):
    r = len(d) // 2
    y, x = np.nonzero(d)
    if not len(y):
        raise ValueError("Empty chart")
    a, b = int(y.min()), int(x.min())
    return Sheet(
        axis,
        int(site[0] // 2 - r + a),
        int(site[1] // 2 - r + b),
        d[a : y.max() + 1, b : x.max() + 1].copy(),
        0.0,
    )


def batches(kernel, v, sites, radius=25):
    for i in range(0, len(sites), 128):
        part = sites[i : i + 128]
        raw, scores = kernel.batch(v, part, radius)
        yield part, raw, scores


def supported(counts):
    faces, n, hits, lo, hi = counts.T
    return (
        (faces >= 80)
        & (n >= 64)
        & (hits >= 0.40 * n)
        & (hits >= np.maximum(lo, hi) + 0.06 * n)
    )


def configuration(mask, alternate):
    if alternate:
        return shift(mask, 4), 4, 18
    return mask, 0, 8


def stacks(sites):
    splits = np.flatnonzero(np.any(np.diff(sites[:, :2], axis=0), axis=1)) + 1
    for stack in np.split(sites, splits):
        if len(stack):
            yield stack


def charts(
    kernel, mask, pitch, axes=(0, 1), offsets=(8,), stride=10, radius=25, *, center=None
):
    for axis in axes:
        v = np.ascontiguousarray(mask.swapaxes(1, 2) if axis else mask)
        for offset in offsets:
            for stack in stacks(launches(v, stride, offset)):
                for seeds, grids, scores in batches(kernel, v, stack, radius):
                    ok = supported(scores)
                    seeds, grids = seeds[ok], grids[ok]
                    if center is not None and len(seeds):
                        grids, _ = kernel.skin(v, seeds, grids, center[axis])
                    for seed, grid in zip(seeds, grids, strict=True):
                        s = crop(axis, seed, grid)
                        s.area = area_cm2(s.xyz((8, 0, 0)), pitch)
                        yield s


def sample_at(grids, y, x):
    """Barycentric interpolation on a complete NW-SE split cell."""
    if not 0 <= y < grids.shape[1] - 1 or not 0 <= x < grids.shape[2] - 1:
        raise ValueError("Point outside chart")
    i, j = int(y), int(x)
    dy, dx = y - i, x - j
    a, b, c, d = (
        grids[:, i, j],
        grids[:, i + 1, j],
        grids[:, i + 1, j + 1],
        grids[:, i, j + 1],
    )
    val = (
        a * (1 - max(dy, dx)) + c * min(dy, dx) + abs(dx - dy) * (b if dy >= dx else d)
    )
    return np.where((a > 0) & (b > 0) & (c > 0) & (d > 0), val, np.nan)


def choose(axis, candidates):
    """Rank each trace by its common support with traces from other launch sites."""
    picks = []
    for seed, g, values, err in candidates:
        z, c = seed[:2] // 2
        matches = shared = 0
        for other, h, _, _ in candidates:
            if np.array_equal(other[:2], seed[:2]):
                continue
            u, vv = other[:2] // 2 - [z, c]
            a = g[max(u, 0) : len(g) + min(0, u), max(vv, 0) : len(g) + min(0, vv)]
            b = h[max(-u, 0) : len(g) - max(0, u), max(-vv, 0) : len(g) - max(0, vv)]
            overlap = (a > 0) & (b > 0)
            shared += int(overlap.sum())
            matches += int((overlap & (abs(a - b) <= 3)).sum())
        score = matches / (shared + 500)
        info = {
            "axis": axis,
            "site": seed.tolist(),
            "offset_error": err,
            "starts": len(candidates),
            "common": shared,
            "agreement": matches,
            "faces": int(values[0]),
            "probes": int(values[1]),
            "hits": int(values[2]),
            "status": "supported"
            if len(candidates) >= 3 and shared >= 200 and matches >= 0.65 * shared
            else "review",
        }
        picks.append((score, -err, info, seed, g))
    _, _, info, seed, g = max(picks, key=lambda t: t[:2])
    return crop(axis, seed, g), info


def crossing_sites(kernel, mask, points, offset=8, radius=25):
    """Trace each launch stack once for all nearby requests."""
    points = np.asarray(points, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or np.any(points < 0)
        or np.any(points >= 4 * np.asarray(mask.shape)[::-1])
    ):
        raise ValueError("Use XYZ within the survey region")
    output = [[] for _ in points]
    for axis in (0, 1):
        v = np.ascontiguousarray(mask.swapaxes(1, 2) if axis else mask)
        positions = points[:, [2, 1 - axis]]
        sites = launches(v, offset=offset)
        candidates = [[] for _ in points]
        for stack in stacks(sites):
            xy = positions / 8 - stack[0, :2] / 2 + radius
            ids = np.flatnonzero(((xy >= 0) & (xy < 2 * radius)).all(1))
            if not len(ids):
                continue
            nearest = {}
            for seeds, grids, counts in batches(kernel, v, stack, radius):
                ok = supported(counts)
                for k in ids:
                    delta = abs(sample_at(grids, *xy[k]) - points[k, axis])
                    ready = np.flatnonzero(ok & (delta <= 4))
                    if not len(ready):
                        continue
                    i = ready[delta[ready].argmin()]
                    if k not in nearest or delta[i] < nearest[k][-1]:
                        nearest[k] = (
                            seeds[i].copy(),
                            grids[i].copy(),
                            counts[i],
                            float(delta[i]),
                        )
            for k, item in nearest.items():
                candidates[k].append(item)
        for k, group in enumerate(candidates):
            if group:
                output[k].append(choose(axis, group))
    for items in output:
        items.sort(
            key=lambda v: (
                v[1]["status"] == "supported",
                v[1]["agreement"] / (v[1]["common"] + 500),
                -v[1]["offset_error"],
            ),
            reverse=True,
        )
    return output


def nearby(kernel, mask, point, offset=8, radius=25):
    return crossing_sites(kernel, mask, [point], offset, radius)[0]


def extract(
    kernel, mask, reg, origin, point, first, dest, *, focused=False, anchor=False
):
    local = np.array(point) - origin[::-1]
    if focused or anchor:
        from march_focus import focus

        found = focus(kernel, mask, local, anchor=anchor)
    else:
        found = nearby(kernel, mask, local, first)
    if not found:
        raise ValueError("No qualifying surface near this point")
    dest.mkdir(exist_ok=False, parents=True)
    source = dict(
        reg, level=2, march=True, alternate=first != 8, query=list(map(float, point))
    )
    if focused or anchor:
        source["focused"] = True
        source["anchor"] = anchor
    saved = []
    for s, info in found:
        xyz = s.xyz(origin)
        s.area = area_cm2(xyz, reg["pitch"])
        folder = dest / f"{info['status']}-axis-{s.axis}.tifxyz"
        write_mesh(folder, xyz, scale=1 / 8)
        provenance = credit()
        provenance.update(source)
        changes = "Local M7 surface tracking, alternating refinement"
        if anchor:
            changes += ", depth correction near the mark"
        provenance.update(changes=changes + " and grid export.", choice=info)
        (folder / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
        saved.append(info)
    save(
        dest / "choices.zip", origin, [s for s, _ in found], dict(source, choices=saved)
    )
    (dest / "choices.json").write_text(json.dumps(saved, indent=2) + "\n")
    print(saved)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scroll")
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--alternate", action="store_true")
    cli.add_argument("--anchor", action="store_true", help="Refine around the mark")
    cli.add_argument(
        "--inner-center",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Use the inward edge at broad launches. Native scan coordinates.",
    )
    cli.add_argument(
        "--focus", action="store_true", help="Place a new launch grid around --near"
    )
    cli.add_argument(
        "--near",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Export at most one chart per axis at a native point",
    )
    args = cli.parse_args()
    if args.inner_center and args.near:
        cli.error("--inner-center is for unseeded regional tracing")
    if (args.focus or args.anchor) and not args.near:
        cli.error("--focus and --anchor require --near X Y Z")
    blosc.set_nthreads(1)
    regions = {
        r["scroll"]: r for r in json.loads((ROOT / "survey-boxes.json").read_bytes())
    }
    reg = regions[args.scroll]
    mask = volume(reg, args.cache, checksums(ROOT / "survey-blocks.csv"))
    mask, shift_voxels, first = configuration(mask, args.alternate)
    if args.near:
        extract(
            March(args.library),
            mask,
            reg,
            np.asarray(reg["zyx"]) * 768 + shift_voxels,
            args.near,
            first,
            args.out,
            focused=args.focus,
            anchor=args.anchor,
        )
        raise SystemExit
    local_center = None
    if args.inner_center:
        local_center = (
            np.asarray(args.inner_center)
            - np.array(reg["zyx"])[::-1][:2] * 768
            - shift_voxels
        )
    data = save(
        args.out,
        np.asarray(reg["zyx"]) * 768 + shift_voxels,
        charts(
            March(args.library),
            mask,
            reg["pitch"],
            offsets=(first,),
            center=local_center,
        ),
        dict(
            reg,
            level=2,
            march=True,
            alternate=args.alternate,
            inner_center=args.inner_center,
        ),
    )
    print(len(data["sheets"]))
