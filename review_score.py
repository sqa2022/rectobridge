"""Score only the forward, hidden-cell part of the published winding metric on CPU."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def use_scorer(upstream, threads=2):
    sys.path.insert(0, str(Path(upstream).resolve()))
    import torch

    torch.set_num_threads(threads)


def evaluate(mesh, xyz, normals, known, area, spacing, chunk=2048):
    """Keep the upstream box, 32 triangles, closest point, coverage and credit.

    The only search change is a CPU KD-tree over the same centred float32
    nodes, instead of dense float32 products. Ties can resolve differently.
    Excluded pin sites are removed later, with the same box for every run.
    """
    import torch
    from surfnet.eval.score import summary
    from surfnet.eval.score_gpu import Grid, _tri_closest

    region = known | area
    truth = xyz[region].astype("f8")
    box = (truth.min(0) - 100, truth.max(0) + 100)
    model = Grid(mesh.astype("f8"), mesh[..., 2] > 0, "cpu", box=box)
    if not len(model.nodes):
        raise ValueError("No vertices in bounds")
    p = torch.as_tensor(xyz[area], dtype=torch.float64)
    n = torch.as_tensor(normals[area], dtype=torch.float64)
    tree = cKDTree(model.n32.numpy())
    nearest = tree.query((p - model.origin).float().numpy())[1]
    error = np.full(area.shape, np.nan)
    hit = np.zeros(area.shape, bool)
    e, c = [], []
    for i in range(0, len(nearest), chunk):
        where = slice(i, i + chunk)
        ids = torch.as_tensor(nearest[where], dtype=torch.long)
        triangles, ok = model.triangles(ids)
        foot, distance = _tri_closest(p[where], triangles, ok)
        delta = foot - p[where]
        depth = (delta * n[where]).sum(-1)
        lateral = (delta - depth[:, None] * n[where]).norm(dim=-1)
        finite = torch.isfinite(distance)
        e.append(torch.where(finite, depth, float("nan")).numpy())
        c.append((finite & (lateral <= 3.0)).numpy())
    error[area] = np.concatenate(e)
    hit[area] = np.concatenate(c)
    result = {"error": error, "covered": hit}
    return summary(result, area, spacing), result
