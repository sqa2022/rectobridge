"""Compare three high-priority regions in CT texture and registered XY."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, uniform_filter

from adjacent import field, probes
from head_to_head import source
from layer_test import candidates
from layers import DATA, download, load
from plates import font
from review import contrast
from turn_book import HUES, overlay
from turn_render import section, texture
from turn_test import reference

SOURCES = (30, 57, 58)


def choose(mask, priority):
    """Highest mean priority among complete 49 by 49 windows. No targets."""
    score = uniform_filter(field(mask, priority).astype("f8"), 49, mode="constant")
    complete = uniform_filter(mask.astype("f8"), 49, mode="constant") > 1 - 1e-8
    if not complete.any():
        raise ValueError("No full crop")
    return np.unravel_index(np.where(complete, score, -1).argmax(), mask.shape)


def render(volume, model, i, refs, out):
    download(refs, i)
    g = reference(refs, f"0139_w{i:03}")
    profile, mask, truth = load(DATA, i)
    check, p, n = probes(g)
    np.testing.assert_array_equal(mask, check)
    guesses, priority = candidates(model, profile, mask)
    y, x = choose(mask, priority)
    box = np.s_[y - 24 : y + 25, x - 24 : x + 25]
    valid = field(mask, np.isfinite(truth))[box]
    print(i, int(y), int(x), valid.mean(), flush=True)
    views = []
    for distance in (guesses["first"], guesses["step"], truth):
        q = np.full_like(g, -1)
        q[mask] = p + n * np.where(np.isfinite(distance), distance, 0)[:, None]
        patch = q[box].copy()
        patch[~valid] = -1
        views.append(patch)
    values = []
    for patch in views:
        img, keep = texture(volume, patch, valid, 20)
        values.append(img)
    high = np.stack(values)
    high -= gaussian_filter(high, (0, 12, 12))
    corr = [np.corrcoef(v[keep], high[2][keep])[0, 1] for v in high[:2]]
    images = np.zeros_like(high, "u1")
    images[:, keep] = contrast(np.stack(values)[:, keep])
    centre = np.rint(views[1][24, 24]).astype(int)
    half = np.array([110, 80, 1])
    lo = centre - half
    with ThreadPoolExecutor(4) as pool:
        cut = contrast(volume.crop(lo, centre + half + 1, pool)[1])
    traces = {
        f"lines{j}": section(q, int(centre[2]), lo[:2]) for j, q in enumerate(views)
    }
    np.savez_compressed(
        out / f"ct-{i}.npz",
        z=centre[2],
        ij=[y, x],
        corr=corr,
        cut=cut,
        images=images,
        **traces,
    )
    print(i, "correlations", np.round(corr, 4), flush=True)


def plate(out, folder):
    sheet = Image.new("RGB", (1660, 1650), "white")
    pen = ImageDraw.Draw(sheet)

    def text(x, y, t, size):
        pen.text((x, y), t, font=font(size), fill="#162223")

    text(36, 17, "A proposal for the neighbouring sheet", 46)
    text(
        36,
        84,
        "Each row pairs a 9.2 mm surface crop with the same axial cut. Windows were selected by model priority alone.",
        23,
    )
    for j, tag in enumerate(["First ridge", "Model", "Reference intersection"]):
        text(260 + 463 * j, 137, tag, 26)
    for index, i in enumerate(SOURCES):
        with np.load(folder / f"ct-{i}.npz") as d:
            top = 191 + index * 465
            pen.line((36, top, 1618, top), fill="#bbc1c4")
            text(36, top + 22, f"W0{i} → {i + 1}", 31)
            text(36, top + 78, "Texture correlation", 20)
            text(36, top + 111, "{:.2f} → {:.2f}".format(*d["corr"]), 28)
            text(36, top + 295, f"XY at z = {int(d['z'])}", 20)
            text(36, top + 329, "2.07 mm wide", 20)
            for j in range(3):
                x = 260 + j * 463
                crop = Image.fromarray(d["images"][j][240:721, :]).resize(
                    (445, 222), Image.Resampling.LANCZOS
                )
                sheet.paste(crop, (x, top + 14))
                img = overlay(d["cut"], d[f"lines{j}"], HUES[j])
                img = img.crop((0, 93, 663, 390)).resize(
                    (445, 199), Image.Resampling.LANCZOS
                )
                sheet.paste(img, (x, top + 247))
    text(
        36,
        1600,
        "PHerc0139   /   9.362 µm per voxel. Pearson correlation compares each full crop with the reference after high-pass filtering.",
        20,
    )
    sheet.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--refs", type=Path, default=Path("windings/meshes"))
    p.add_argument("--cache", type=Path, default=Path("chunks"))
    args = p.parse_args()
    from next_layer import read_model

    model = read_model()
    args.folder.mkdir(exist_ok=True, parents=True)
    v = source("PHerc0139", args.cache)
    for i in SOURCES:
        if not (args.folder / f"ct-{i}.npz").exists():
            render(v, model, i, args.refs, args.folder)
    plate(args.out, args.folder)


if __name__ == "__main__":
    main()
