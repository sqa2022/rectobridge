"""Render the two controls directly from aggregate tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean


def chart(directory):
    def read(name):
        with (directory / f"join-ct-{name}.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 380" width="1050" height="380" font-family="Arial,sans-serif" font-size="15">',
        "<title>CT warning rates by map order and artificial end displacement</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, body, size=15, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{body}</text>'
        )

    def line(x, y, x2, y2, width=1, dashed=False):
        pattern = ' stroke-dasharray="6 5"' if dashed else ""
        parts.append(
            f'<path d="M{x} {y} L{x2} {y2}" fill="none" stroke="black" stroke-width="{width}"{pattern}/>'
        )

    def marker(x, y, open_circle):
        color = "white" if open_circle else "black"
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="5" stroke="black" stroke-width="2" fill="{color}"/>'
        )

    text(22, 30, "CT warnings by registered order", 21)
    text(548, 30, "Warnings after moving one endpoint", 21)
    for x, body, open_circle in [
        (28, "Adjacent", True),
        (202, "Other order", False),
        (554, "Bridge", True),
        (720, "Original cell", False),
    ]:
        marker(x, 61, open_circle)
        text(x + 14, 66, body)
    line(520, 14, 520, 355)
    order = read("order")
    for j, scan in enumerate(dict.fromkeys(r["scan"] for r in order)):
        y = 114 + 56 * j
        text(22, y + 5, scan)
        a, b = [int(r["flag"]) / int(r["measured"]) for r in order if r["scan"] == scan]
        line(155, y, 465, y)
        for v, sign in ((a, True), (b, False)):
            x = 155 + 310 * v
            marker(x, y, sign)
            text(x, y - 11, f"{v:.1%}", 14, "middle")
    for i in range(5):
        text(155 + 77.5 * i, 320, f"{25 * i}%", 14, "middle")
    text(22, 354, "One sampled departure per map pair", 15)
    shifts = read("shifts")
    for t in range(5):
        y = 294 - 49 * t
        text(593, y + 5, f"{25 * t}%", 14, "end")
        line(604, y, 1016, y, 0.6, True)
    for path in ("incoming", "bridge"):
        prev = None
        for distance in (0, 25, 50, 100, 150):
            value = mean(
                float(r["mean_seam_rate"])
                for r in shifts
                if r["path"] == path and abs(int(r["shift_um"])) == distance
            )
            x, y = 610 + 2.62 * distance, 294 - 196 * value
            if prev:
                line(*prev, x, y, 2, path == "bridge")
            if path == "bridge":
                text(x, 320, str(distance), 14, "middle")
            prev = x, y
            marker(x, y, path == "bridge")
    text(548, 354, "Offset in µm · equal weight per scan and seam", 15)
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    (a.directory / "join-ct-warnings.svg").write_text(
        chart(a.directory), encoding="utf-8"
    )
