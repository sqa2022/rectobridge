"""Package a reference-free inference example and the CT review console."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from adjacent import field, fingerprint, probes
from layer_slices import CASES, region
from layer_test import candidates
from layers import DATA, ROOT, download, load
from plates import font
from turn_book import encode
from turn_test import reference

COLOURS = ["#aecbfa", "#ffb44c", "#18ffdb", "#ffffff"]
INK = "#142324"


def example(refs, out):
    src = download(refs, 58)
    g = reference(refs, src.name)
    profile, mask, _ = load(DATA, 58)
    np.testing.assert_array_equal(mask, probes(g)[0])
    buf = io.BytesIO()
    np.savez_compressed(
        buf, source=fingerprint(g), counts=np.rint(profile * 9).astype("u1")
    )
    with zipfile.ZipFile(
        out / "next-sheet.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        z.writestr("w058-m7.npz", buf.getvalue())
        for item in ("x.tif", "y.tif", "z.tif", "meta.json"):
            data = (src / item).read_bytes()
            if item == "meta.json":
                data = json.dumps({**json.loads(data), "uuid": "w058.tifxyz"}).encode()
            z.writestr(f"w058.tifxyz/{item}", data)
        z.writestr("NOTICE.md", (ROOT / "NOTICE.md").read_bytes())
        z.writestr(
            "README.txt",
            "Use the W058 trace and m7 counts with adjacent.py. Run from the repository root after extracting this archive.\npython adjacent.py w058.tifxyz proposal.tifxyz --profiles w058-m7.npz\nThe proposal is for review. The target is absent. See https://github.com/sqa2022/rectobridge/blob/main/ADJACENT.md\n",
        )


def review_archive(folder, out):
    with zipfile.ZipFile(
        out / "review-patches.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for directory in sorted(folder.glob("PHerc0139_w*.tifxyz")):
            for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
                z.write(directory / name, f"{directory.name}/{name}")
        z.writestr("NOTICE.md", (ROOT / "NOTICE.md").read_bytes())
        z.writestr(
            "README.txt",
            "PHerc0139 t2. Each source has two nested sets of review proposals, keeping at most 25% or 50% of source vertices. Use one set at a time. Check against the scan before tracing. See https://github.com/sqa2022/rectobridge/blob/main/ADJACENT.md\n",
        )


def info(model, i, refs, cuts):
    g = reference(refs, f"0139_w{i:03}")
    profile, mask, truth = load(DATA, i)
    guess, priority = candidates(model, profile, mask)
    order = np.argsort(-priority, kind="stable")
    ranks = np.empty(len(order), int)
    ranks[order] = 1 + 100 * np.arange(len(order)) // len(order)
    box = region(i)
    xy = g[box]
    errors = np.abs(guess["step"] - truth)
    values = [np.zeros(len(order)), guess["first"], guess["step"], truth]
    planes = [field(mask, x)[box] for x in values]
    lines = [
        [round(float(v), 3) if np.isfinite(v) else None for v in x.ravel()]
        for x in planes
    ]
    scan = np.load(cuts / f"w{i:03}.npy")
    data = {
        "x": box[1].start,
        "y": box[0].start,
        "score": round(100 * (errors <= 2).mean(), 1),
        "base": round(100 * (np.abs(guess["first"] - truth) <= 2).mean(), 1),
        "top": round(100 * (errors[ranks <= 25] <= 2).mean(), 1),
        "rank": field(mask, ranks)[box].ravel().tolist(),
        "xyz": np.rint(xy).astype(int).reshape(-1, 3).tolist(),
        "lines": lines,
        "scan": encode(scan.reshape(-1, 961)),
    }
    return data, planes, scan


def draw(paper, i, y, data, planes, scan):
    pen = ImageDraw.Draw(paper)

    def label(x, dy, s, size):
        pen.text((x, y + dy), s, fill=INK, font=font(size))

    label(36, 0, f"W0{i} → W0{i + 1}", 36)
    label(36, 57, "Within two voxels", 22)
    label(36, 96, f"First ridge    {data['base']:.1f}%", 23)
    label(36, 134, f"Model          {data['score']:.1f}%", 23)
    label(36, 187, "Top quarter", 22)
    label(36, 217, f"{data['top']:.1f}%", 34)
    x = 294
    for k in (1, 2):
        err = np.abs(planes[k] - planes[3])
        pixels = np.full((49, 49, 3), [32, 118, 115], "u1")
        pixels[err > 2] = [235, 176, 77]
        pixels[err > 6] = [175, 57, 43]
        pixels[~np.isfinite(err)] = [222, 225, 225]
        tile = Image.fromarray(pixels).resize((245, 245), Image.Resampling.NEAREST)
        paper.paste(tile, (x, y + 10))
        label(x, 261, ["", "First ridge", "Model"][k], 22)
        x += 264
    for idx, k in enumerate([1, 2]):
        top = y + idx * 149
        img = Image.fromarray(scan[24]).resize((980, 118))
        paper.paste(img, (x, top))
        for j in [0, 3, k]:
            pts = planes[j][24]

            def at(t, pts=pts, top=top):
                return x + int(t * 979 / 48), top + int((pts[t] + 15.5) * 118 / 69)

            for a in range(49):
                if not np.isfinite(pts[a]):
                    continue
                u, v = at(a)
                if j != 3 and a and np.isfinite(pts[a - 1]):
                    pen.line([at(a - 1), (u, v)], fill=COLOURS[j], width=2)
                if j == 3:
                    pen.ellipse(
                        (u - 3, v - 3, u + 3, v + 3), fill="#fff", outline="#222"
                    )
        label(
            x,
            top - y + 120,
            ["", "First ridge", "Model"][k]
            + "   /   white dots mark the withheld trace",
            19,
        )


def book(refs, cuts, out):
    from next_layer import read_model

    model = read_model()
    docs = {}
    paper = Image.new("RGB", (1840, 856), "white")
    pen = ImageDraw.Draw(paper)
    pen.text((36, 14), "From one winding to the next", fill=INK, font=font(46))
    pen.text((36, 81), "PHerc0139    /    All attempts", fill=INK, font=font(19))
    pen.text((294, 81), "Error on a 9.2 mm crop", fill=INK, font=font(19))
    pen.text(
        (822, 81),
        "CT along the middle row, sampled normal to the source sheet",
        fill=INK,
        font=font(19),
    )
    for row, i in enumerate(CASES):
        data, planes, scan = info(model, i, refs, cuts)
        docs[i] = data
        draw(paper, i, 126 + row * 326, data, planes, scan)
    for x, c, text in [
        (36, "#207673", "≤ 2 voxels"),
        (229, "#ebb04d", "2–6"),
        (341, "#af392b", "> 6"),
        (455, "#d9ddde", "No reference hit"),
    ]:
        pen.rectangle((x, 801, x + 20, 821), fill=c)
        pen.text((x + 30, 798), text, fill=INK, font=font(21))
    pen.text(
        (822, 798),
        "Blue marks the source. Orange follows the first ridge. Green shows the model.",
        font=font(21),
        fill=INK,
    )
    paper.save(out / "adjacent.png")
    template = (ROOT / "crossing_view.html").read_text(encoding="utf8")
    (out / "crossings.html").write_text(
        template.replace(
            "__DATA__", json.dumps(docs, separators=(",", ":"), allow_nan=False)
        ),
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cuts", type=Path)
    p.add_argument("--reviews", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    example(args.refs, args.out)
    if args.cuts:
        book(args.refs, args.cuts, args.out)
    if args.reviews:
        review_archive(args.reviews, args.out)


if __name__ == "__main__":
    main()
