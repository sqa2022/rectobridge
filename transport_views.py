"""Compare fixed-grid traces on the largest side request at every public site."""

import argparse
import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

from front_control import solver
from head_to_head import source
from plates import font
from recenter import load as prior
from recenter_eval import read_table
from review import contrast
from ripple import Surface
from trace_plates import read_ct
from transport import load
from transport_eval import predictions, requests
from turn_render import section, texture

HERE = Path(__file__).resolve().parent
NAMES = ["Papyrus Front", "RectoBridge", "Reference"]


def selection(rows):
    result = []
    for site in sorted({r["site"] for r in rows}):
        side = [r for r in rows if r["site"] == site and "_side_" in r["case"]]
        result.append(min(side, key=lambda r: (-r["cells"], r["case"])))
    return result


def chart(request, out):
    key, _, _, seed, k, area, _, p, _, _ = request
    n = int(np.sqrt(area.sum()))
    pf = out["front_fixed"]
    if pf.shape[:2] == area.shape:
        pf = pf[area].reshape(n, n, 3)
    else:
        if pf.shape[0] != n:
            raise ValueError(key)
        np.testing.assert_array_equal(pf[:, :-n].reshape(-1, 3), seed[k])
        pf = pf[:, -n:]
    fields = [pf] + [q[area].reshape(n, n, 3) for q in (out["fixed"], p)]
    if any((q[..., 2] <= 0).any() for q in fields):
        raise ValueError("Incomplete chart")
    return fields


def encode(image):
    f = io.BytesIO()
    Image.fromarray(image).save(f, "WEBP", lossless=True)
    return base64.b64encode(f.getvalue()).decode("ascii")


def visible(mesh, z, lo):
    lines = section(mesh, int(z), lo[:2])
    inside = (lines.min(axis=1) <= (201, 129)).all(1) & (lines.max(axis=1) >= -1).all(1)
    return lines[inside].tolist()


def disagreement(volume, front, fit):
    """Largest local difference along the surface normal, without using the label."""
    mid = (front + fit) * 0.5
    normal = np.cross(*np.gradient(mid, axis=(0, 1)))
    gap = np.abs(np.sum((front - fit) * normal, axis=2)) / np.linalg.norm(
        normal, axis=2
    ).clip(1)
    gap = uniform_filter(gap, size=15, mode="constant")
    # The masked scan has blank areas, even inside some reference charts.
    # Require CT beneath both estimates, without consulting the hidden surface.
    for surface in (front, fit):
        present = read_ct(volume, surface.reshape(-1, 3)).reshape(gap.shape) > 0
        gap[uniform_filter(present.astype("f4"), 15, mode="constant") < 0.95] = -1
    h = min(24, len(front) // 3)
    gap = gap[h:-h, h:-h]
    if gap.max() < 0:
        raise ValueError("No disagreement crop with scan coverage")
    return tuple(int(c + h) for c in np.unravel_index(gap.argmax(), gap.shape))


def view(volume, fields, y, x, h):
    crop = np.s_[y - h : y + h, x - h : x + h]
    valid = np.ones((2 * h, 2 * h), bool)
    raw = [texture(volume, q[crop], valid, 5)[0] for q in fields]
    pos = np.rint(fields[-1][y, x]).astype(int)
    half = np.array([100, 64, 8])
    lo = pos - half
    with ThreadPoolExecutor(2) as pool:
        slab = volume.crop(lo, pos + half + 1, pool)
    cuts = contrast(slab[::2])
    lines = [
        [visible(mesh, z, lo) for mesh in fields]
        for z in range(lo[2], pos[2] + 1 + half[2], 2)
    ]
    return {
        "at": [y, x],
        "width": 2 * h,
        "lo": lo.tolist(),
        "texture": [encode(im) for im in contrast(np.stack(raw))],
        "ct": [encode(im) for im in cuts],
        "lines": lines,
    }


def panel(volume, request, out, row):
    fields = chart(request, out)
    n = len(fields[-1])
    c = n // 2
    y, x = disagreement(volume, *fields[:2])
    return {
        "key": row["case"],
        "site": row["site"].replace("0139_w", "W").replace("-", " / L"),
        "scores": [round(100 * row[t], 2) for t in ("front_fixed", "fixed")],
        "n": n,
        "center": view(volume, fields, c, c, min(c, 55)),
        "gap": view(volume, fields, y, x, min(y, x, n - y, n - x, 39)),
    }


def decode(image):
    return Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")


def figure(panels, target):
    # Best, lower median and worst relative to the comparator, all shown.
    ordered = sorted(panels, key=lambda r: r["scores"][1] - r["scores"][0])
    choices = [ordered[-1], ordered[(len(ordered) - 1) // 2], ordered[0]]
    canvas = Image.new("RGB", (1156, 1570), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(NAMES):
        draw.text(
            (270 + 351 * col, 11), label, font=font(25), anchor="mt", fill="black"
        )
    for i, row in enumerate(choices):
        r = {**row, **row["gap"]}
        y = 50 + 507 * i
        for j, txt in enumerate(
            [*r["site"].split(" / "), "", "z", str(r["lo"][2] + 8)]
        ):
            draw.text((14, y + 18 + 27 * j), txt, fill="black", font=font(20))
        for col in range(3):
            x = 109 + 351 * col
            im = decode(r["texture"][col])
            im = im.crop(
                (0, round(im.height * 0.125), im.width, round(im.height * 0.875))
            )
            canvas.paste(im.resize((335, 251), Image.Resampling.LANCZOS), (x, y))
            ct = decode(r["ct"][4]).resize((1340, 860), Image.Resampling.BICUBIC)
            line = ImageDraw.Draw(ct)
            for a, b in r["lines"][4][col]:
                line.line(
                    tuple(
                        ((xx + 0.5) * 1340 / 201 - 0.5, (yy + 0.5) * 860 / 129 - 0.5)
                        for xx, yy in (a, b)
                    ),
                    fill="#ffcd38",
                    width=8,
                )
            canvas.paste(ct.resize((335, 215), Image.Resampling.LANCZOS), (x, y + 257))
            if col < 2:
                draw.text(
                    (x + 167, y + 476),
                    f"{r['scores'][col]:.2f}",
                    font=font(18),
                    anchor="mt",
                    fill="black",
                )
    canvas.save(target)


def publish(panels, dest):
    if len(panels) != 12:
        raise ValueError("Missing sites")
    text = (HERE / "transport_views.html").read_text(encoding="utf-8")
    data = json.dumps(panels, separators=(",", ":"))
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "transport.html").write_text(
        text.replace("/*PANELS*/", data), encoding="utf-8"
    )
    figure(panels, dest / "transport.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--windings", type=Path, default=Path("windings"))
    p.add_argument("--cache", type=Path, default=Path("m7"))
    p.add_argument("--ct", type=Path, default=Path("chunks"))
    args = p.parse_args()
    volume = Surface(args.cache)
    ct = source("PHerc0139", args.ct)
    control = solver(volume)
    net, old = load(), prior()
    rows = selection(read_table(HERE / "results/transport-public.csv"))
    lookup = {r["case"]: r for r in rows}
    panels = {}
    for request in requests(args.windings, True):
        key = request[0]
        if key in lookup:
            out = predictions(volume, net, old, control, *request[3:7], public=True)
            panels[key] = panel(ct, request, out, lookup[key])
    publish([panels[row["case"]] for row in rows], args.dest)


if __name__ == "__main__":
    main()
