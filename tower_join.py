"""Connect angular sectors of a full-height trace and test interior cuts."""

import argparse
from pathlib import Path

from band_join import link_file
from mates import table

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--branch", action="store_true")
    a = cli.parse_args()
    report = link_file(a.source, a.dest, branch=a.branch)
    print(report, flush=True)
    table(a.report, [report])
