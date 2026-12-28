"""Package registered ink and both mesh levels as a local, server-free reader."""

import argparse
import base64
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from faults import priority, select
from mates import table
from radial import area_cm2
from repair import write_mesh
from rim import SCROLLS, Refinement, anchored
from rim_support import annotate, caution
from turn_test import reference


def bundle(path, *arrays):
    """One resource per field. The offline reader never needs a network request."""
    parts = [
        base64.b64encode(zlib.compress(a.tobytes(), 1)).decode("ascii") for a in arrays
    ]
    path.write_text(
        "window.addField(" + json.dumps(path.stem) + "," + json.dumps(parts) + ");",
        encoding="ascii",
    )


def pages(root, scroll):
    for t in SCROLLS[scroll][3]:
        stem = f"{scroll}_t{t:03}"
        yield t, stem, ""
        for tail in ("b", "c"):
            name = stem + tail
            if (root / name).is_dir():
                yield t, name, tail


def source_flags(grade, q, added, t, sc):
    valid = (q[..., 2] > 0) & (added == 0)
    warning = caution(sc, t, q[..., 2])
    if grade.shape != valid.shape or grade.max() > 4:
        raise ValueError("Unexpected marks")
    v = np.where(valid, np.array([128, 1, 2, 4, 8], "u1")[grade], 0).astype("u1")
    v[added == 1] = 16
    v[added == 2] = 32
    v[warning & (q[..., 2] > 0)] |= 64
    return v


def page(sc, t, name, tail, source, second, refined, ink, library, dest):
    scan, um, pitch, _ = SCROLLS[sc]
    folder = second if tail else source
    raw = reference(folder, name)
    valid = (raw > 0).all(axis=2)
    raw[~valid] = -1
    mark = tifffile.imread(folder / name / "mark.tif")
    if tail:
        full, added = anchored(library, raw, pitch)
        out = dest / "extra" / name
        write_mesh(
            out,
            full,
            {"volume_id": scan, "voxel_size": um},
            scale=2 / pitch,
            compression="deflate",
        )
        tifffile.imwrite(
            out / "growth.tif", added, metadata=None, compression="deflate"
        )
        flags = annotate(mark, valid, added, full[..., 2], caution(sc, t, full[..., 2]))
        tifffile.imwrite(out / "flags.tif", flags, metadata=None, compression="deflate")
        q = full[::2, ::2].copy()
    else:
        q = reference(refined, name)[::2, ::2].copy()
        added = tifffile.imread(refined / name / "growth.tif")
    if not (
        np.array_equal(q[valid], raw[valid])
        and np.array_equal(q[..., 2] > 0, valid | (added > 0))
        and not added[valid].any()
    ):
        raise ValueError("Anchor mismatch: " + name)
    flags = source_flags(mark, q, added, t, sc)
    alert = select(priority(raw, pitch), valid, int(((mark > 1) & valid).sum()))
    h, w = valid.shape
    with Image.open(ink) as im:
        if im.size != (4 * w, 4 * h):
            raise ValueError("Registration mismatch: " + name)
        im.thumbnail((212, 192), Image.Resampling.LANCZOS)
        im.save(dest / "thumb" / (name + ".jpg"), quality=88)
    shutil.copyfile(ink, dest / "ink" / (name + ".jpg"))
    bundle(dest / "data" / (name + ".js"), q.astype("<f4"), flags, alert.astype("u1"))
    return {
        "scroll": sc,
        "turn": t,
        "layer": tail or "a",
        "name": name,
        "h": h,
        "w": w,
        "original": int(valid.sum()),
        "marked": int(alert.sum()),
        "growth": int(np.count_nonzero(added)),
        "input_cm2": round(area_cm2(raw, um), 6),
        "output_cm2": round(area_cm2(q, um), 6),
    }


def prepare(dest):
    for f in ("data", "thumb", "ink"):
        (dest / f).mkdir(parents=True, exist_ok=True)


def build(sc, source, second, refined, ink, library, dest):
    prepare(dest)
    kernel = Refinement(library)
    rows = []
    for t, name, tail in pages(second, sc):
        rows.append(
            page(
                sc,
                t,
                name,
                tail,
                source,
                second,
                refined,
                ink / (name + ".jpg"),
                kernel,
                dest,
            )
        )
    table(dest / (sc + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sc", choices=SCROLLS)
    for k in ("source", "second", "refined", "ink", "library", "dest"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
