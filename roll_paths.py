"""Connect winding grids in arbitrary order and audit the resulting paths."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

from bands import REGIONS
from mates import table
from passage import build
from passage_input import sheets

SHEETWALK = {
    "PHerc0139": ("20260102150214", 2.399),
    "PHerc0332": ("20251211183505", 2.399),
    "PHerc0343": ("20250521140437", 8.64),
    "PHerc0814": ("20260309142202", 2.399),
    "PHerc1299": ("20260309130042", 2.399),
    "PHerc1451": ("20260319101107", 2.399),
    "PHercMANB": ("20260323091048", 2.399),
    "PHercParis4": ("20260411134726", 2.4),
}

ORIGIN = {
    "tl": "https://raw.githubusercontent.com/marttibot/turnlinks-data/b5dad31f7175f40059235f3c7653aedede4c151e/",
    "sw": "https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.1.0/",
}


def archives():
    manifest = Path(__file__).with_name("results") / "roll-archives.csv"
    rows = defaultdict(list)
    with manifest.open() as f:
        for row in csv.DictReader(f):
            name = row["archive"].split("_")[0].split("-")[0]
            rows[name].append(row)
    return dict(rows)


def obtain(folder, row):
    folder.mkdir(parents=True, exist_ok=True)
    name = row["archive"]
    if Path(name).name != name or not name.startswith("PHerc"):
        raise ValueError("Unexpected archive name")
    path = folder / name
    if path.exists():
        verify(path, row)
        return
    import tempfile

    with tempfile.TemporaryDirectory(dir=folder) as temp:
        local = Path(temp) / name
        with (
            urlopen(ORIGIN[row["source"]] + name, timeout=120) as response,
            local.open("xb") as stream,
        ):
            for data in iter(lambda: response.read(1024 * 1024), b""):
                if stream.tell() + len(data) > int(row["bytes"]):
                    raise ValueError("Larger than listed")
                stream.write(data)
        verify(local, row)
        local.rename(path)


def verify(path, row):
    size = int(row["bytes"])
    if path.name != row["archive"] or path.stat().st_size != size:
        raise ValueError(f"Wrong size or name: {path}")
    # The two hosts supply a Git blob id and a release checksum, respectively.
    h = (
        hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        if row["source"] == "tl"
        else hashlib.sha256()
    )
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    if h.hexdigest() != row["check"]:
        raise ValueError(f"Different archive: {path}")


def frame(scan):
    if scan in SHEETWALK:
        return (*SHEETWALK[scan], scan, 1)
    return REGIONS[scan]["scan"], REGIONS[scan]["pitch"], scan + "_best", -1


def read(scan, paths):
    volume, unit, key, _ = frame(scan)
    checks = archives()[scan]
    for path, row in zip(paths, checks, strict=True):
        verify(path, row)
    pitches = set()
    for s in sheets(paths, key, unit / 1000):
        m = s.meta
        pitches.add(round(s.pitch, 6))
        if m.get("coordinates", m).get("volume_uuid") != volume or len(pitches) != 1:
            raise ValueError(f"Wrong volume or mixed pitches in {scan}")
        yield s


def chains(names, links):
    """Place each map exactly once, starting a new strip at every free end."""
    names = set(names)
    succ = {e["left"]: e["right"] for e in links}
    ends = set(succ.values())
    if (
        len(links) != len(succ)
        or len(links) != len(ends)
        or not (ends | set(succ)) <= names
    ):
        raise ValueError("Fork or missing map")
    paths = []
    for start in sorted(names - ends):
        path = [start]
        while path[-1] in succ:
            path.append(succ[path[-1]])
        paths.append(path)
    if sum(map(len, paths)) != len(names):
        raise ValueError("Cycle")
    return paths


def audit(scan, data):
    volume, unit, _, step = frame(scan)
    rows = data["maps"]
    links = data["links"]
    paths = chains(rows, links)
    missed = sum(int(e["right"][1:]) - int(e["left"][1:]) != step for e in links)
    retained = sum(r["area"] for r in rows.values()) - sum(
        r["duplicate"] for r in links
    )
    if abs(retained - data["unique_mm2"]) > 1e-4:
        raise ValueError("Area mismatch")
    return {
        "scan": scan,
        "volume": volume,
        "voxel_um": unit,
        "source": "Sheetwalk" if step == 1 else "TurnLinks",
        "maps": len(rows),
        "seams": len(links),
        "off_order": missed,
        "paths": len(paths),
        "longest": max(map(len, paths)),
        "native_largest_cm2": round(data["native_largest_mm2"] / 100, 3),
        "joined_largest_cm2": round(data["joined_largest_mm2"] / 100, 3),
        "unique_cm2": round(retained / 100, 3),
        "overlaps_cm2": round(sum(r["duplicate"] for r in links) / 100, 3),
    }


def run(scan, paths, out):
    data = build(read(scan, paths), out)
    ordered = chains(data["maps"], data["links"])
    (out / "paths.json").write_text(json.dumps(ordered, indent=2) + "\n")
    return audit(scan, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scan", choices=archives())
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing winding archives"
    )
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    results = []
    for scan, files in archives().items():
        if args.scan and scan != args.scan:
            continue
        paths = [args.source / item["archive"] for item in files]
        if args.fetch:
            for item in files:
                obtain(args.source, item)
        if args.inputs_only:
            if not args.fetch:
                for path, item in zip(paths, files, strict=True):
                    verify(path, item)
            continue
        row = run(scan, paths, args.out / scan)
        print(row, flush=True)
        results.append(row)
    if results:
        table(args.out / "rolls.csv", results)
