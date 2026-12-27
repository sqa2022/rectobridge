"""Score the downloadable archives with the AllSheets evaluator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from radial import BOXES, MICRONS, SIZE, export

COMMIT = "c2194d303a7714ddd40ed2f695f99903c23b1347"


def score(evaluate, reference, archive, number):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "meshes"
        export(archive, dest)
        paths = sorted(dest.glob("*.tifxyz"))
        result = evaluate(reference, paths, BOXES[number], SIZE, MICRONS)
        for piece in result["pieces"]:
            piece["mesh"] = Path(piece["mesh"]).name
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path, help="AllSheets benchmark directory")
    p.add_argument("refs", type=Path, help="Parent of 0139_w028 and 0139_w039")
    p.add_argument("archives", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark.resolve(strict=True)))
    import evaluate

    if Path(evaluate.__file__).resolve() != (args.benchmark / "evaluate.py").resolve():
        raise ImportError("Unexpected benchmark module")
    data = {
        "benchmark": f"https://github.com/JorisViaudQuantAI/allsheets/tree/{COMMIT}/benchmark",
        "scores": {},
    }
    for number in BOXES:
        archive = args.archives / f"radial-w{number:03}.zip"
        ref = args.refs / f"0139_w{number:03}"
        result = score(evaluate.evaluate, ref, archive, number)
        print(number, {k: v for k, v in result.items() if k != "pieces"}, flush=True)
        data["scores"][archive.name] = {
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "origin_zyx": BOXES[number],
            "size_zyx": SIZE,
            "voxel_um": MICRONS,
            "reference": ref.name,
            "result": result,
        }
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
