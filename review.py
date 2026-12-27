"""Standalone CT profile viewer. No upload, web server, or JS dependencies."""

import base64
import json
from pathlib import Path

import numpy as np

from bridge import CONTEXT, OFFSETS, banks, frame
from geometry import predict


def contrast(image):
    lo, hi = np.percentile(image, [1, 99])
    return np.clip((image.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def project(centre, normal, points):
    return np.sum((points - centre) * normal, axis=-1)


def write_review(path, grid, weights, image, repaired, truth=None):
    width = weights.shape[1]
    a, b = banks(grid, width)
    _, centre, normal = frame(a, b, width)
    sl = np.s_[:, CONTEXT:-CONTEXT]
    proposals = {"Geometry": predict(a, b, weights), "CT fit": repaired}
    if truth is not None:
        proposals["Reference"] = truth
    lines = {
        key: project(centre[sl], normal[sl], xyz).astype(float).round(3).tolist()
        for key, xyz in proposals.items()
    }
    data = {
        "lines": lines,
        "pixels": base64.b64encode(contrast(image).tobytes()).decode(),
        "rows": len(grid),
        "cols": image.shape[1],
        "depth": len(OFFSETS),
        "context": CONTEXT,
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*PROFILES*/", json.dumps(data, separators=(",", ":"))))
