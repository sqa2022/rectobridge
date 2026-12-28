"""Turn ordering, crossings and lossless reconstruction on small surfaces."""

import itertools
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from helix import GRID, Kernel, flat, guard, measure, prune
from helix_check import audit_sources, check_mesh, necks
from helix_cross import edges
from helix_faces import faces
from helix_flat import distortions, expand, flatten, monotone, tensors
from helix_graph import assign, offsets
from helix_score import turns
from radial import Grid, Patch, area_cm2
from repair import write_mesh


def patch(r=1100, h=12, w=16, x=0):
    return Patch(0, x, np.full((h, w), 8 * r, np.uint16))


class Turns(unittest.TestCase):
    def test_flatten_cylinder_and_grid_endpoints(self):
        p = patch(1000, h=17, w=33)
        uv, minimum = flatten(p)
        self.assertGreater(minimum, 0)
        np.testing.assert_array_equal(expand(uv, 8, 16, 32), uv[:, -1, -1])
        old, new = distortions(p, uv, 8)
        self.assertEqual(len(new), 2 * 16 * 32)
        self.assertGreater(old.min(), 0.4)
        self.assertLess(new.max(), 1e-5)
        self.assertLess(monotone(uv[:, ::-1]), 0)

    def test_metric_against_real_chords(self):
        p = patch(1300, h=5, w=7)
        p.radius += np.arange(35, dtype="u2").reshape(5, 7) * 6
        xyz = p.xyz(GRID)
        for i, (e, f, g, _) in enumerate(tensors(p.radius / 8)):
            ab = xyz[i, 1] - xyz[i, 0]
            bd = xyz[1, 1 - i] - xyz[0, 1 - i]
            np.testing.assert_allclose(
                [e[0, 0], f[0, 0], g[0, 0]], [ab @ ab, ab @ bd, bd @ bd], atol=0.01
            )
        with self.assertRaises(ValueError):
            flatten(patch(r=0))

    def test_exact_objective(self):
        u = np.array([0, 1, 2, 0, 0])
        v = np.array([1, 2, 3, 2, 3])
        d = np.array([1, 0, 1, 1, 1])
        a = np.array([9, 5, 4, 5, 12])
        b = np.array([1, 5, 1, 1, 1])

        def objective(t):
            e = t[v] - t[u] - d
            return np.maximum(e * b, -e * a).sum()

        optimal = min(
            objective(np.array(t)) for t in itertools.product(range(4), repeat=4)
        )
        result = offsets(4, u, v, d, a, b)
        self.assertEqual(objective(result), optimal)
        self.assertEqual(result.tolist(), [0, 1, 1, 2])

    def test_invalid_arcs(self):
        for u in (-1, 2):
            with self.assertRaises(ValueError):
                offsets(2, [u], [1], [1], [1], [0])

    def test_shuffled_helix(self):
        grid = Grid(1344, 12, 48)
        order = [4, 2, 0, 3, 1]
        items = []
        for level in order:
            p = patch(r=700 + 12 * level, h=32, w=48)
            p.radius += 2 * np.arange(48, dtype="u2")
            p.radius[7:10, 9:16] = 0
            items.append((grid, {}, p))
        out = assign(items, side=16, stride=2)
        for level, t in zip(order, out, strict=True):
            self.assertTrue((t == level).all())
        with self.assertRaises(ValueError):
            assign(items, side=11)

    def test_angular_wrap_counted_once(self):
        p = patch(x=GRID.angles - 3)
        parts = list(turns(GRID, p))
        self.assertEqual([i for i, _ in parts], [0, 1])
        np.testing.assert_array_equal(parts[0][1][:, -1], parts[1][1][:, 0])
        self.assertAlmostEqual(
            measure(p), sum(area_cm2(xyz) for _, xyz in parts), places=6
        )

    def test_shift_and_tangent(self):
        stack = np.arange(12).reshape(2, 2, 3)
        self.assertEqual(flat(stack)[0].tolist(), [0, 1, 2, 6, 7, 8])
        r = np.full((6, 12), 60, "f4")
        owner = np.ones_like(r, "u2")
        owner[:, 6:] = 2
        r[:, 6:] += 6
        prune(r, owner)
        self.assertTrue((r[:, 5:7] == 0).all())
        self.assertEqual(np.count_nonzero(owner), 60)

    def test_new_boundary_needs_signal_across_cut(self):
        r = np.full((4, 16), 12, "f4")
        mask = np.zeros((3, 4, 8, 4), "u1")
        ids = np.ones_like(r, "u2")
        ids[:, 8:] = 2
        mask[1, :3, 7, 1] = 128 >> 5
        self.assertEqual(guard(r, ids, mask), 2)
        self.assertTrue((r[3, 7:9] == 0).all())
        self.assertTrue((r[:3] > 0).all())

    def test_each_seam_edge_belongs_to_a_face(self):
        p = patch(h=8, w=10)
        ids = np.ones_like(p.radius)
        ids[:, 5:] = 2
        p.radius[0, :] = 0
        p.radius[0, 4:6] = 8800
        p.radius[1, 4] = 0
        found = [
            (axis, len(u)) for name, axis, u, _ in edges(p, ids) if name == "chart"
        ]
        self.assertEqual(found, [("angle", 6)])

    def test_face_groups_and_offsets(self):
        p = patch(100, 4, 6)
        ids = np.ones_like(p.radius)
        ids[:, 3:] = 2
        ids[1, 1] = 0
        raw = np.zeros((4, 768, 320), np.uint8)
        raw[:, :, 12] = 8
        available = np.ones((45, 64, 64), bool)
        v = faces(p, ids, raw, available)
        self.assertEqual(v[:, 0].tolist(), [8, 3, 4])
        np.testing.assert_array_equal(v[:, 0], v[:, 2])
        self.assertEqual(v[:, 3:].sum(), 0)

    def test_thin_neck(self):
        p = patch(h=18, w=30)
        p.radius[:, 12:17] = 0
        p.radius[7:9, 12:17] = 9200
        base, thin, *_ = necks(p)
        self.assertAlmostEqual(measure(p), base["largest_cm2"], places=5)
        self.assertEqual(thin["components"], 2)
        self.assertLess(thin["largest_cm2"], base["cm2"] * 0.6)

    def test_check_source_and_spacing(self):
        first = patch(r=800, w=768)
        second = patch(r=810, w=768)
        p = Patch(0, 0, np.hstack([first.radius, second.radius]))
        ids = np.ones_like(p.radius)
        ids[:, 768:] = 2
        ids[3, 1234] = 0
        added, gap = audit_sources(p, ids, [first, second])
        self.assertEqual(gap, 10)
        np.testing.assert_allclose(added[0], p.xyz(GRID)[3, 1234], rtol=1e-6)
        ids[1, 30] = 2
        with self.assertRaises(ValueError):
            audit_sources(p, ids, [first, second])
        with self.assertRaises(ValueError):
            audit_sources(
                Patch(0, 0, np.tile(first.radius, (1, 2))), np.ones_like(ids), [first]
            )

    def test_disk_round_trip(self):
        p = patch(x=5020)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "mesh"
            write_mesh(out, p.xyz(GRID), scale=1 / GRID.dz)
            check_mesh(p, out)
            p.radius[1, 1] += 1
            with self.assertRaises(ValueError):
                check_mesh(p, out)


@unittest.skipUnless(os.getenv("HELIX_LIB"), "Set HELIX_LIB to test the CPU kernels")
class Native(unittest.TestCase):
    def setUp(self):
        self.lib = Kernel(os.environ["HELIX_LIB"])

    def test_every_longest_path(self):
        data = np.array(
            [[5, 10, 40, 15, 20], [5, 11, 10, 16, 21], [8, 13, 22, 28, 39]], "f4"
        )
        a = data.T.copy()[:, None, :]
        self.assertEqual(self.lib.order(a), 3)
        np.testing.assert_array_equal(
            a[:, 0, :].T, [[5, 10, 0, 15, 20], [5, 0, 0, 16, 21], [8, 13, 22, 28, 39]]
        )

    def test_exhaustive_spacing_oracle(self):
        rays = np.array(list(itertools.product((0, 3, 8, 9, 13), repeat=5)), "f4")
        data = rays.T.copy()[:, None, :]
        self.lib.order(data)
        want = np.zeros_like(rays)
        for j, ray in enumerate(rays):
            best, common = -1, 0
            for mask in range(32):
                if mask.bit_count() < best:
                    continue
                idx = [k for k in range(5) if mask >> k & 1]
                if any(ray[k] == 0 for k in idx) or any(
                    ray[b] - ray[a] < 5 for a, b in itertools.pairwise(idx)
                ):
                    continue
                common = mask if len(idx) > best else common & mask
                best = len(idx)
            for k in range(5):
                if common >> k & 1:
                    want[j, k] = ray[k]
        np.testing.assert_array_equal(data[:, 0, :].T, want)

    def test_complete_and_refuse(self):
        mask = np.zeros((10, 10, 8), np.uint8)
        a = np.full((10, 10), 22, "f")
        a[4, 4] = a[6, 7] = 0
        mask[4, 4, 2] = 2
        self.assertEqual(self.lib.complete(a, mask), 1)
        self.assertEqual(a[4, 4], 22)
        self.assertEqual(a[6, 7], 0)
        self.assertEqual(self.lib.complete(a, mask), 0)
        with self.assertRaises(ValueError):
            self.lib.complete(a, mask[:, :6].copy())

    def test_no_unsafe_stride(self):
        with self.assertRaises(ValueError):
            self.lib.order(np.ones((2, 4, 4), "f")[:, :, ::2])
        with self.assertRaises(ValueError):
            self.lib.order(np.ones((385, 1, 1), "f"))
        self.assertEqual(
            self.lib.order(np.arange(1, 194, dtype="f").reshape(-1, 1, 1) * 8), 0
        )
