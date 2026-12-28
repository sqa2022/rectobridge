"""Run the inner-face check on the eight published boxes and compare fixed rays."""

import argparse
import json
from pathlib import Path

from march_local import March
from march_score import run
from march_summary import rows
from mates import table
from ray_summary import load
from survey import ROOT

# Half of the XY side lengths in the level-zero volume metadata.
CENTERS = {
    "PHerc0175A": 4681.5,
    "PHerc0175B": 4806.5,
    "PHerc0306B": 4424.5,
    "PHerc0483A": 4424.5,
    "PHerc0483B": 4171.5,
    "PHerc0490A": 4550.5,
    "PHerc0846A": 3863,
    "PHerc0846B": 3929.5,
}


def summarize(out, baseline, *, alternate=False):
    first, skin = load(baseline), load(out)
    if first.keys() != skin.keys():
        raise ValueError("Different strips")
    earlier = {
        (r["scroll"], int(r["strip"])): r for r in rows(ROOT / "march-strips.csv")
    }
    for name in CENTERS:
        group = sorted(i for i in first if i.startswith(name + "-"))
        if len(group) != sum(key[0] == name for key in earlier):
            raise ValueError("Expected the complete panel")
        stats = rows(out / (name + "-stats.csv"))
        if len(stats) != 2 or {int(s["axis"]) for s in stats} != {0, 1}:
            raise ValueError("Expected two axis passes")
        if any(int(s["offset"]) != (18 if alternate else 8) for s in stats):
            raise ValueError("Launch offset and baseline disagree")
        report = {"scroll": name, "strips": len(group), "n": len(group) * 336}
        for key in ("accepted", "broad"):
            report[key] = sum(int(s[key]) for s in stats)
        items = []
        for i, key in enumerate(group):
            if not int(first[key]["n"]) == int(skin[key]["n"]) == 336:
                raise ValueError("Different sample size")
            old = earlier[name, i]
            count = int(skin[key]["single3"])
            items.append(
                {
                    "scroll": name,
                    "strip": i,
                    "first_any": int(first[key]["at3"]),
                    "inner_any": int(skin[key]["at3"]),
                    "first_one": int(first[key]["single3"]),
                    "ridge": int(old["alternate" if alternate else "main"]),
                    "inner": count,
                    "mixed": max(count, int(old["earlier"])),
                    "all_sets": max(
                        count,
                        int(old["combined_alternate" if alternate else "combined"]),
                    ),
                }
            )
        for key in (
            "first_any",
            "inner_any",
            "first_one",
            "ridge",
            "inner",
            "mixed",
            "all_sets",
        ):
            report[key] = sum(r[key] for r in items)
        yield report, items


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("strips", "cache", "first_pass_csv", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--alternate", action="store_true")
    args = cli.parse_args()
    regions = {
        r["scroll"]: r for r in json.loads((ROOT / "survey-boxes.json").read_bytes())
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, center in CENTERS.items():
        run(
            March(args.library),
            args.strips,
            args.cache,
            regions[name],
            args.out,
            alternate=args.alternate,
            inner_center=(center, center),
        )
    panels = list(summarize(args.out, args.first_pass_csv, alternate=args.alternate))
    table(args.out / "skin.csv", [r for r, _ in panels])
    table(args.out / "skin-strips.csv", [s for _, part in panels for s in part])
