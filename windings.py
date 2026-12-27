"""Reconstruct the 80 published cases from upstream recipes and public meshes."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from prepare import HOST, get


def fetch(item):
    remote, local = item
    if local.exists():
        return
    data = get(HOST + remote)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(data)
    print(local, len(data), flush=True)


def build(upstream, work):
    # Replay the authors' RNG even for unscored perturbation cases. Sampling
    # just the requested windows changes the positions on later windings.
    sys.path.insert(0, str(upstream.resolve()))
    import torch
    from PIL import Image
    from surfnet.common import tifxyz
    from surfnet.data.sheet import CELL_UM
    from surfnet.eval.cases import (
        draft_offsets,
        extent,
        layout,
        place_blocks,
        place_windows,
    )
    from surfnet.infer.correct import _to_model_grid
    from surfnet.infer.surface import normals

    from repair import write_mesh

    results = upstream / "docs/results"
    rows = [
        json.loads(line)["case"]
        for line in (results / "scores.jsonl").read_text().splitlines()
    ]
    selected = {c["name"]: c for c in rows}
    expected = {
        line.split()[1]
        for line in (results / "subset80.txt").read_text().splitlines()
        if line and not line.startswith("#")
    }
    assert set(selected) == expected and len(expected) == 80
    examples = {
        json.loads(f.read_bytes())["name"]: f.parent
        for f in (upstream / "examples").glob("*/case.json")
    }
    found = set()
    for cfgfile in ("cases.yaml", "cases_ctx64.yaml"):
        cfg = yaml.safe_load((upstream / "benchmark" / cfgfile).read_bytes())
        rng = np.random.default_rng(cfg["seed"])
        for sf in cfg["surfaces"]:
            raw, mask, _ = tifxyz.read(work / "meshes" / sf["name"])
            pitch = CELL_UM / sf["pitch_um"]
            xyz, valid, _, _ = _to_model_grid(raw, mask, {}, pitch)
            normal = normals(
                torch.from_numpy(xyz), torch.from_numpy(valid), None
            ).numpy()
            count = cfg["locations"][sf["set"]]
            size = max(map(extent, cfg["cases"]))
            centers = sf.get("centres") or [
                (y + size // 2, x + size // 2)
                for y, x in place_blocks(valid, size, count, rng)
            ]
            for ci, case in enumerate(cfg["cases"]):
                n = extent(case)
                for li, (y, x) in enumerate(
                    place_windows(valid, n, count, centers, rng)
                ):
                    k, s = layout(n, case, rng)
                    if case["kind"] == "correct":
                        draft_offsets(k, s, case, 13.0, rng)
                        continue
                    name = (
                        f"{sf['name']}__{ci:02d}_{case['kind']}_{case['layout']}"
                        f"_k{case['known']}_s{case['size']}__L{li}"
                    )
                    if name not in selected:
                        continue
                    c = selected[name]
                    assert [y, x] == c["origin"] and n == c["extent"], (
                        name,
                        y,
                        x,
                        c["origin"],
                    )
                    cut = np.s_[y : y + n, x : x + n]
                    k &= valid[cut]
                    s &= valid[cut]
                    assert (
                        k.sum() == c["known_cells"] and s.sum() == c["target_cells"]
                    ), name
                    arrays = {
                        "P": xyz[cut].astype("f4"),
                        "N": normal[cut].astype("f4"),
                        "V": valid[cut],
                        "K": k,
                        "S": s,
                    }
                    if name in examples:
                        with np.load(examples[name] / "arrays.npz") as check:
                            for key, value in arrays.items():
                                np.testing.assert_allclose(
                                    value, check[key], rtol=0, atol=1e-6
                                )
                    path = work / "cases" / name
                    found.add(name)
                    if (path / "case.json").exists():
                        continue
                    write_mesh(
                        path / "sheet.tifxyz",
                        np.where(k[:, :, None], arrays["P"], -1),
                        scale=1 / pitch,
                    )
                    Image.fromarray(k.astype("u1") * 255).save(path / "known.png")
                    Image.fromarray(s.astype("u1") * 255).save(path / "area.png")
                    np.savez_compressed(path / "arrays.npz", **arrays)
                    (path / "case.json").write_text(json.dumps(c, indent=2))
            print(sf["name"], len(found), flush=True)
    assert found == expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--download-only", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load((a.upstream / "benchmark/cases.yaml").read_bytes())
    meshes = a.work / "meshes"
    jobs = [
        (f"{sf['mesh']}/{axis}.tif", meshes / sf["name"] / f"{axis}.tif")
        for sf in cfg["surfaces"]
        for axis in "xyz"
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    if not a.download_only:
        build(a.upstream, a.work)


if __name__ == "__main__":
    main()
