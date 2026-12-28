"""Reduce the two height runs and the three long-strip controls to numeric tables."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from mates import table


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(folder):
    with ZipFile(folder / "joined.zip") as z:
        index = json.loads(z.read("index.json"))
    charts = index["sheets"]
    links = read(folder / "connections.csv")
    contacts = read(folder / "roll" / "contacts.csv")
    control = read(folder / "roll" / "control.csv")
    strips = read(folder / "roll" / "strips.csv")
    return {
        "sampling": "mixed" if "native" in index["source"] else "coarse",
        "windows": index["source"]["windows"],
        "proposed": len(links),
        "accepted": sum(int(r["accepted"]) for r in links),
        "charts": len(charts),
        "vertices": sum(r["vertices"] for r in charts),
        "cm2": index["cm2"],
        "largest": max(r["cm2"] for r in charts),
        "start_z": min(r["row"] for r in charts) * index["grid"]["dz"],
        "last_z": max(r["row"] + r["shape"][0] - 1 for r in charts)
        * index["grid"]["dz"],
        "angular": len(contacts),
        "kept": sum(int(r["accepted"]) for r in contacts),
        "strips": len(strips),
        "strip_cm2": sum(float(r["cm2"]) for r in strips),
        "largest_strip": max(float(r["cm2"]) for r in strips),
        **{
            f"control_{k}": sum(int(r[k]) for r in control)
            for k in ("both", "selected", "correct")
        },
    }


def combined(strict, local, smooth):
    rows = [read(folder / "extended.csv") for folder in (strict, local, smooth)]
    for three in zip(*rows, strict=True):
        lead = {k: three[0][k] for k in ("strip", "before", "original")}
        if any(row[k] != val for k, val in lead.items() for row in three):
            raise ValueError("Mismatched native anchors")
        for name, row in zip(("strict", "local", "smooth"), three, strict=True):
            for key in ("donors", "after", "vertices"):
                lead[f"{name}_{key}"] = row[key]
        yield lead


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("coarse", "full", "strict", "local", "smooth", "dest"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    table(a.dest / "height-overview.csv", [summarize(a.coarse), summarize(a.full)])
    table(a.dest / "reach.csv", list(combined(a.strict, a.local, a.smooth)))
