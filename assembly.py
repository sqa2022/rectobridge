"""Register a connected set of surface grids in one fixed coordinate frame."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import block_diag, coo_matrix, vstack
from scipy.sparse.linalg import spsolve

from registration import anchor, penalty, weights


@dataclass
class Contact:
    a: str
    b: str
    xy: np.ndarray  # b row/col, a row/col, 3D tangent-plane residual

    def points(self, name):
        if name == self.a:
            return self.xy[:, 2:4]
        if name == self.b:
            return self.xy[:, :2]
        raise KeyError(name)

    @cached_property
    def motion(self):
        return anchor(self.points(self.b), self.points(self.a))

    @cached_property
    def support(self):
        rotation, offset = self.motion
        miss = self.points(self.b) @ rotation + offset - self.points(self.a)
        return len(self.xy) / (1 + np.median(np.linalg.norm(miss, axis=1)))


def components(contacts):
    neighbors = defaultdict(set)
    for e in contacts:
        neighbors[e.a].add(e.b)
        neighbors[e.b].add(e.a)
    for root in sorted(neighbors):
        if root not in neighbors:
            continue
        todo = [root]
        group = set()
        while todo:
            node = todo.pop()
            if node not in group:
                todo.extend(neighbors.pop(node))
                group.add(node)
        yield sorted(group), [e for e in contacts if e.a in group]


def reference(nodes, contacts):
    degree = defaultdict(float)
    for e in contacts:
        degree[e.a] += e.support
        degree[e.b] += e.support
    return max(sorted(nodes), key=lambda name: degree[name])


def tree(nodes, contacts, root):
    """Visit the strongest boundary contact first. Store child to parent motion."""
    poses = {root: (np.eye(2), np.zeros(2))}
    chosen = []
    while len(poses) < len(nodes):
        cut = [e for e in contacts if (e.a in poses) != (e.b in poses)]
        if not cut:
            raise ValueError("Disconnected charts")
        edge = max(cut, key=lambda e: e.support)
        a, b = edge.a, edge.b
        r, d = edge.motion
        if b in poses:
            a, b = b, a
            r = r.T
            d = -d @ r
        rotation, offset = poses[a]
        poses[b] = r @ rotation, d @ rotation + offset
        chosen.append(edge)
    return poses, chosen


def rigid(points, pose):
    rotation, offset = pose
    return points @ rotation + offset


def closure(poses, e):
    """Check handedness and median displacement around a cycle."""
    rotation = poses[e.b][0].T @ e.motion[0] @ poses[e.a][0]
    if np.linalg.det(rotation) < 0:
        return np.inf
    delta = rigid(e.points(e.b), poses[e.b]) - rigid(e.points(e.a), poses[e.a])
    return float(np.median(np.linalg.norm(delta, axis=1)))


class Layout:
    def __init__(self, shapes, links, root=None, step=12):
        """Fix the root. Solve both endpoints of every accepted overlap together."""
        if not 2 <= len(shapes) <= 128 or step < 2:
            raise ValueError(
                "Expected 2 to 128 patches and a control spacing of at least two"
            )
        if not links or any(
            e.a not in shapes or e.b not in shapes or e.a == e.b for e in links
        ):
            raise ValueError("Expected links between distinct known patches")
        self.root = reference(shapes, links) if root is None else root
        if self.root not in shapes:
            raise ValueError("Unknown reference")
        self.step = step
        self.shapes = shapes
        self.poses, self.tree = tree(shapes, links, self.root)
        self.ignored = []
        self.links = []
        for e in links:
            if closure(self.poses, e) > 12 and all(e is not a for a in self.tree):
                self.ignored.append(e)
            else:
                self.links.append(e)
        self.knots = {}
        self.block = {}
        size = 0
        for k in self.poses:
            if k == self.root:
                continue
            shape = tuple((np.array(shapes[k]) - 1) // step + 2)
            self.knots[k] = shape
            self.block[k] = slice(size, size + int(np.prod(shape)))
            size = self.block[k].stop
        self.size = size
        self.values = None

    def basis(self, k, points):
        if np.any((points < 0) | (points > np.array(self.shapes[k]) - 1)):
            raise ValueError("Outside grid")
        return weights(points, self.knots[k], self.step)

    def matrix(self, k, points):
        if k == self.root:
            return coo_matrix((len(points), self.size))
        w = self.basis(k, points).tocoo()
        return coo_matrix(
            (w.data, (w.row, w.col + self.block[k].start)),
            shape=(len(points), self.size),
        )

    def fit(self, rounds=3):
        """Small bending energy outside the overlap. Downweight outlying ties."""
        if rounds < 1:
            raise ValueError("Need at least one fit")
        matrices = []
        targets = []
        for e in self.links:
            a, b = e.points(e.a), e.points(e.b)
            matrices.append(self.matrix(e.b, b) - self.matrix(e.a, a))
            targets.append(rigid(a, self.poses[e.a]) - rigid(b, self.poses[e.b]))
        mat = vstack(matrices, format="csr")
        rhs = np.vstack(targets)
        reg = block_diag(
            [penalty(shape) for shape in self.knots.values()], format="csc"
        )
        wt = np.ones(len(rhs))
        for _ in range(rounds):
            transpose = mat.multiply(wt[:, None]).T.tocsr()
            self.values = spsolve((transpose @ mat + reg).tocsc(), transpose @ rhs)
            distance = np.linalg.norm(mat @ self.values - rhs, axis=1)
            wt = 0.35 / distance.clip(0.35)
        if not np.isfinite(self.values).all():
            raise ValueError("Singular layout")
        return self

    def project(self, k, points):
        out = rigid(points, self.poses[k])
        if k != self.root and self.values is not None:
            out += self.basis(k, points) @ self.values[self.block[k]]
        return out

    def errors(self, e):
        delta = self.project(e.b, e.points(e.b)) - self.project(e.a, e.points(e.a))
        return np.linalg.norm(delta, axis=1)
