"""Compare short CT signatures in both directions across the FiberJoin gaps."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter1d

from join_scan import fetch_blocks
from layer_fetch import public
from layer_order import order_vote
from layer_panels import locate, panels, read_layers
from layer_resample import depths, frames, read, tiles
from mates import table


def signature(images, heights):
    """Centre each profile on a nearby bright ridge and retain its fine texture."""
    center = heights * 100 + 180
    valid = (center >= 10) & (center <= 350)
    center = np.nan_to_num(center, nan=180).clip(10, 350)
    plane = np.arange(3)[None, :, None, None]
    column = np.arange(241)[None, None, None, :]
    offsets = np.arange(-9, 10)[None, None, :, None]
    pixels = images[plane, np.rint(center[:, :, None] + offsets).astype(int), column]
    smooth = gaussian_filter(pixels, (0, 0, 2, 4))
    ridge = (smooth - smooth.min(2, keepdims=True)) * np.exp(-0.5 * (offsets / 3) ** 2)
    shift = (ridge * offsets).sum(2) / np.maximum(ridge.sum(2), 1)
    refined = (center + shift).clip(6, 354)
    valid &= smooth.max(2) > 10
    z = refined[:, :, None] + np.arange(-5, 6)[None, None, :, None]
    i = z.astype(int)
    values = images[plane, i, column] * (1 - (z - i)) + images[plane, i + 1, column] * (
        z - i
    )
    profile = (values * valid[:, :, None]).sum(1) / np.maximum(valid.sum(1)[:, None], 1)
    high = gaussian_filter1d(profile, 0.9) - gaussian_filter1d(profile, 4)
    complete = uniform_filter1d((valid.sum(1) >= 2).astype(float), size=13) > 0.99
    high *= complete[:, None]
    high /= np.maximum(np.sqrt(np.mean(high**2, axis=(1, 2), keepdims=True)), 1e-5)
    high *= np.minimum(1, complete.sum(1)[:, None, None] / 150)
    return high, np.where(valid[:, 1], refined[:, 1] / 100 - 1.8, np.nan)


def compare(left, right):
    """Maximise cross-correlation over lateral offsets up to 0.4 mm."""
    a, b = (np.fft.rfft(x, n=512) for x in (left, right))
    corr = np.fft.irfft(np.einsum("icf,jcf->ijf", a, b.conj()), n=512)
    return np.roll(corr, 40, axis=2)[:, :, :81].max(2) / np.prod(left.shape[1:])


def best(score):
    choices = np.flatnonzero(score > 1e-10)
    if len(choices) < 2:
        return None
    i, j = choices[np.argsort(-score[choices])[:2]]
    return int(i) if score[i] - score[j] > 1e-9 else None


def score(folder, layers, front, spacing, trial):
    signatures = []
    for (p, basis), sign in zip(frames(front, spacing), (-1, 1), strict=True):
        images = read(folder, p, basis)
        heights = depths(layers.values(), p, basis, spacing, sign)
        signatures.append(signature(images, heights))
    (left, near), (right, far) = signatures
    index = {name: i for i, name in enumerate(layers)}
    source = index[trial["source"]]
    ids = [index[name] for name in trial["names"]]
    corr = compare(left, right)
    pick = best(corr[source, ids])
    mutual = pick is not None and best(corr[:, ids[pick]]) == source
    order = best(order_vote(near, far)[0][ids])
    good = trial["right"]
    return {
        "forward": int(pick is not None),
        "forward_correct": int(pick is not None and good[pick]),
        "mutual": int(mutual),
        "mutual_correct": int(mutual and good[pick]),
        "local_order": int(order is not None),
        "local_correct": int(order is not None and good[order]),
    }


def replay(root, mesh, cache, scan, download):
    name, _, config, path = next(p for p in panels(root) if p[:2] == (scan, "tear"))
    spec = json.loads(config.read_bytes())
    layers, scale = read_layers(mesh / name, spec)
    spacing = spec["voxel_um"] / 1000 / spec["ct_scale"]
    trials = json.loads(path.read_bytes())["trials"]
    fronts = [locate(layers, scale, t) for t in trials]
    origin = public(name, spec["ct"])
    if download:
        needed = set().union(
            *(tiles(p, basis) for f in fronts for p, basis in frames(f, spacing))
        )
        meta = json.loads((mesh / name / "ct.json").read_bytes())
        fetch_blocks(cache, name, origin, meta, needed, 6, 4)
    if (cache / name / "origin.txt").read_text().strip() != origin:
        raise ValueError("Unexpected CT volume")
    for i, (front, t) in enumerate(zip(fronts, trials, strict=True)):
        values = score(cache / name, layers, front, spacing, t)
        yield {"scroll": name, "index": i, **values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fiberjoin", "mesh", "cache", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("scroll", choices=("PHerc0139", "PHerc0172", "PHerc1667"))
    parser.add_argument("--download", action="store_true")
    a = parser.parse_args()
    table(a.output, list(replay(a.fiberjoin, a.mesh, a.cache, a.scroll, a.download)))
