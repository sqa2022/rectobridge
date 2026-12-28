"""Trace one sheet in a local frame and correct the surface along its normal."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from bands import BANDS, REGIONS, manifest
from incline_train import weights
from march_focus import rank, tracks
from march_local import March
from radial import connected, credit, decode
from repair import write_mesh
from scipy import ndimage as nd

SIDE = 96
CENTRE = 20


def boxes(scroll, marks, cache):
    """Gather many 384-voxel ROIs in one pass over the band manifest."""
    marks = np.asarray(marks, float)
    names = [key for key, (tag, _) in BANDS.items() if scroll == tag]
    if (
        not names
        or marks.ndim != 2
        or marks.shape[1] != 3
        or not np.isfinite(marks).all()
    ):
        raise ValueError("Expected known acquisition and a list of XYZ marks")
    if (
        np.any(marks < 0)
        or np.any(marks >= 9984)
        or np.any(marks[:, 2] < 5376)
        or (scroll == "PHerc0800" and np.any(marks[:, 2] >= 6912))
    ):
        raise ValueError("Mark outside the band")
    origin = np.rint(marks[:, ::-1] / 8).astype(int) * 2 - SIDE // 2
    data = np.zeros((len(marks), SIDE, SIDE, SIDE // 8), np.uint8)
    for band in names:
        for k, group in enumerate(manifest(cache, band)):
            for file, y, x in group:
                start = np.array([BANDS[band][1] + k, y, x]) * 192
                use = np.where(
                    ((origin < start + 192) & (origin + SIDE > start)).all(1)
                )[0]
                if not len(use):
                    continue
                block = decode(file)
                for i in use:
                    lo = np.maximum(origin[i], start)
                    hi = np.minimum(origin[i] + SIDE, start + 192)

                    def pick(v, lo=lo, hi=hi):
                        return tuple(
                            slice(m, n) for m, n in zip(lo - v, hi - v, strict=True)
                        )

                    chunk = np.unpackbits(data[i], axis=-1)
                    chunk[pick(origin[i])] = block[pick(start)] > 0
                    data[i] = np.packbits(chunk, axis=-1)
    return origin[:, ::-1] * 4, data


def frame(v, mark):
    """Use the dominant gradient as depth. Choose two orthogonal paper axes."""
    q = np.rint(mark[::-1] / 4).astype(int)
    block = v[tuple(slice(i - 8, i + 9) for i in q)].astype("f")
    if block.shape != (17, 17, 17):
        raise ValueError("Mark too close to crop boundary")
    a = np.stack(np.gradient(nd.gaussian_filter(block, 0.75)), axis=-1)[
        ..., ::-1
    ].reshape(-1, 3)
    r = np.indices((17, 17, 17)).reshape(3, -1).T - (mark[::-1] / 4 - q + 8)
    w = np.exp(-np.sum(r * r, axis=1) / 24)
    _, mat = np.linalg.eigh(a.T @ (w[:, None] * a))
    x = mat[:, 2]
    if x[np.argmax(abs(x))] < 0:
        x = -x
    y = np.cross([0, 0, 1] if abs(x[2]) < 0.9 else [1, 0, 0], x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def launches(kernel, v, mark, rotation):
    """Reslice at the mark and let the existing tracker vote across launches."""
    matrix = rotation[::-1, ::-1]
    center = np.array([48, 48, 32])
    a = nd.affine_transform(
        v,
        matrix,
        offset=mark[::-1] / 4 - matrix @ center,
        output_shape=(96, 96, 64),
        order=1,
        output=np.float32,
    )
    mask = (a >= 0.4).astype("u1")
    records = tracks(kernel, mask, center[:2], 4 * center, limit=8)
    if not records:
        return np.zeros((4, 41, 41), "f")
    best, _ = rank(records)
    grids = np.stack([t[1] for t in records])
    use = (grids > 0) & ((np.abs(grids - best) < 6) | (best == 0))
    mean = (grids * use).sum(0) / np.maximum(1, use.sum(0))
    return np.stack(
        [best, np.where(best > 0, mean, best), (grids > 0).mean(0), use.mean(0)]
    ).astype("f")


def inputs(kernel, mask, mark):
    """Combine agreement between launches and 25 samples through the sheet."""
    rotation = frame(mask, mark)
    b, sm, allvotes, votes = launches(kernel, mask, mark, rotation)
    valid = b > 0
    if not valid.any():
        b = np.full_like(b, 128.0)
    else:
        b = b[
            tuple(
                nd.distance_transform_edt(
                    ~valid, return_distances=False, return_indices=True
                )
            )
        ]
    y, x = np.indices(b.shape)
    pos = (
        np.stack([b - 128, (x - CENTRE) * 8, (y - CENTRE) * 8], -1) @ rotation.T + mark
    )
    coords = pos[..., None, :] + np.arange(-24, 25, 2)[:, None] * rotation[:, 0]
    profiles = nd.map_coordinates(
        mask, np.moveaxis(coords[..., ::-1], -1, 0) / 4, order=1, output=np.float32
    )
    f0 = np.where(valid, sm - b, 0)
    f1 = (b - 128) / 8
    dist = np.hypot(y - CENTRE, x - CENTRE)
    extra = np.stack(
        [
            valid,
            votes,
            allvotes,
            f0.clip(-3, 3),
            f1.clip(-4, 4),
            np.exp(-(dist**2) / 16),
            np.full_like(b, (b[CENTRE, CENTRE] - 128) / 4),
        ],
        -1,
    )
    return np.concatenate([profiles, extra], -1).astype("f"), b, rotation


@torch.inference_mode()
def predict(net, images, base):
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    d = torch.cat([net(block)[:, 0] for block in x.split(32)]).numpy()
    return base + 4 * d


def grid(mark, rotation, depth, mask):
    """Retain only the connected set of complete faces at the original mark."""
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite depth")
    values = np.where(mask, depth, np.nan)
    for i, j, part in connected(values):
        h, w = part.shape
        if not (
            i <= CENTRE < i + h
            and j <= CENTRE < j + w
            and part[CENTRE - i, CENTRE - j] > 0
        ):
            continue
        y, x = np.indices(part.shape)
        coords = (
            np.stack([part - 128, (x + j - CENTRE) * 8, (y + i - CENTRE) * 8], -1)
            @ rotation.T
            + mark
        )
        coords[part <= 0] = -1
        return coords.astype("f")
    return None


def trace(kernel, model, mask, point, offset):
    images, basis, r = inputs(kernel, mask, point - offset)
    if not images[:, :, 25].any():
        return None
    result = predict(model, images[None], basis[None])[0]
    return grid(point, r, result, images[:, :, 25] > 0)


def export(path, g, scroll, *, grown=False):
    if g is None:
        raise ValueError("No connected sheet near mark")
    write_mesh(path, g, scale=1 / 8)
    source = dict(
        credit(),
        scan=scroll + " " + REGIONS[scroll]["scan"],
        changes="Local tangent tracing on M7 with learned normal displacements.",
        training_reference="ATLAS-15k, Samir Lerognon, 2026 (MIT)",
        reference_url="https://huggingface.co/datasets/Qualzz20/ATLAS-15k",
    )
    if grown:
        source["changes"] += " Extended by overlapping projected triangle faces."
    (path / "source.json").write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--scroll", choices=["PHerc0175A", "PHerc0800"], required=True)
    parser.add_argument("--point", nargs=3, type=float, required=True)
    a = parser.parse_args()
    point = np.asarray(a.point)
    origin, data = boxes(a.scroll, point[None], a.cache)
    mesh = trace(
        March(a.library),
        weights(a.model),
        np.unpackbits(data[0], axis=-1),
        point,
        origin[0],
    )
    export(a.output, mesh, a.scroll)
