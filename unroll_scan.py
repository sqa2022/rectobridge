"""Run the independent M7 path for a full scan, with optional native CT fields."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from atlas_sample import SCANS


def settings(code):
    if code not in SCANS:
        raise ValueError("Unknown scan")
    if code == "0139":
        return "139-fine", 48, 2, 1536, 8
    if code.startswith("0175"):
        return code[1:], 32, 4, 1536, 8
    return code, 24, 4, 768, 16


def run(script, *args):
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name(script + ".py")),
            *map(str, args),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=SCANS)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing source blocks"
    )
    parser.add_argument(
        "--ct", type=Path, help="Local CT cache for five sampling fields"
    )
    parser.add_argument(
        "--weights", type=Path, help="Local Reader V5 weights for those fields"
    )
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    if a.weights and not a.ct:
        parser.error("Specify the CT cache with --ct")
    if a.weights and not a.weights.is_file():
        parser.error("Missing Reader V5 model")
    libs = {}
    for key in ("RADIAL_LIB", "HELIX_LIB", "RIBBON_LIB"):
        if not os.environ.get(key):
            parser.error("Set " + key + " to the compiled library")
        libs[key] = Path(os.environ[key]).resolve(strict=True)
    code = a.code
    label, sectors, scale, angles, dz = settings(code)
    fetch = ["--fetch"] if a.fetch else []
    dest = a.dest
    scan, ordered = dest / ("scan-" + code), dest / ("out-" + code)
    ribbon = dest / (code + ".zip")
    index = a.masks / (label + ".json")
    run("scan_inputs", a.masks, label, *fetch)
    run(
        "full_scan",
        a.masks / label,
        index,
        libs["RADIAL_LIB"],
        scan,
        "PHerc" + code,
        "--sectors",
        sectors,
        "--scale",
        scale,
        "--angles",
        angles,
        "--dz",
        dz,
        "--workers",
        a.workers,
    )
    run("meridians", scan)
    run("sweep_order", scan)
    run("spiral_scan", scan, libs["HELIX_LIB"], ordered)
    run("atlas_uv", scan)
    run(
        "ribbon",
        "repair",
        ordered / "strips.zip",
        a.masks / label,
        index,
        libs["RIBBON_LIB"],
        dest / ("mask-" + code),
        ribbon,
        "--check",
        dest / (code + "-cuts.csv"),
    )
    run("ribbon_score", libs["RIBBON_LIB"], dest / (code + "-stats.csv"), ribbon)
    if a.ct:
        run("atlas_sample", code, scan, a.ct, dest / "samples", *fetch)
        run("transect", code, scan, a.ct, dest / "fields", *fetch)
        if a.weights:
            from atlas_profiles import load, process
            from mates import table

            model = load(a.weights)
            roots = [dest / "samples"] + [dest / "fields" / str(i) for i in range(1, 5)]
            results = [
                dict(field=i, **process(root, code, model))
                for i, root in enumerate(roots)
                if (root / (code + ".npz")).exists()
            ]
            table(dest / (code + "-profiles.csv"), results)


if __name__ == "__main__":
    main()
