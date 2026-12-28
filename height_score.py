"""Check each scale against the same native-coordinate t2 reference vertices."""

import argparse
from itertools import pairwise
from pathlib import Path

from mates import table
from radial_audit import Distances, charts, points, refs


def coverage(native, full, folder, library):
    queries, cuts = points(refs(folder))
    estimates = []
    with Distances(library, queries) as index:
        for path in (native, full):
            index.reset()
            for i, g in charts(path):
                index.update(g, i)
            estimates.append(index.d2.copy())
    for i, (start, stop) in enumerate(pairwise(cuts)):
        a, b = [d[start:stop] for d in estimates]
        result = {"winding": i + 23, "vertices": stop - start}
        for limit in (3, 6, 8):
            good = a <= limit**2
            other = b <= limit**2
            result.update(
                {
                    f"native{limit}": int(good.sum()),
                    f"height{limit}": int(other.sum()),
                    f"either{limit}": int((good | other).sum()),
                    f"both{limit}": int((good & other).sum()),
                }
            )
        yield result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "reference", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--native",
        type=Path,
        default=Path(__file__).parent / "results" / "radial-scan.zip",
    )
    cli.add_argument("--library", type=Path, required=True)
    args = cli.parse_args()
    rows = list(coverage(args.native, args.full, args.reference, args.library))
    table(args.output, rows)
    print({k: sum(row[k] for row in rows) for k in rows[0] if k != "winding"})
