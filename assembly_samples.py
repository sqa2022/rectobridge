"""Make small replayable examples from the eligible ATLAS shards."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from assemble import run
from assembly_study import groups
from mates import records
from repair import read_mesh, write_mesh

EXAMPLES = (1, 14, 34, 38)


def build(source, results, out):
    jobs = {i: set(shapes) for i, (shapes, _) in enumerate(groups()) if i in EXAMPLES}
    wanted = set.union(*jobs.values())
    with tempfile.TemporaryDirectory() as temp, ZipFile(out, "x", ZIP_DEFLATED) as z:
        root = Path(temp)
        for r, g in records(source, wanted):
            name = r["id"]
            idx = next(k for k, v in jobs.items() if name in v)
            write_mesh(
                root / str(idx) / "inputs" / (name + ".tifxyz"),
                g,
                {"volume_id": r["scan"]},
            )
        for i in jobs:
            paths = sorted((root / str(i) / "inputs").glob("*.tifxyz"))
            dest = root / str(i) / "output"
            report = run(paths, dest)
            ref = results / f"group-{i:03d}.tifxyz"
            x, _ = read_mesh(ref)
            y, _ = read_mesh(dest / "assembly-0000.tifxyz")
            np.testing.assert_allclose(x, y, atol=0.0001, rtol=0)
            print(i, report["groups"][0]["checks"], flush=True)
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "results", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.source, a.results, a.out)
