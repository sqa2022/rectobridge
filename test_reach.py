"""Geometry invariants for extending a native multi-turn strip."""

import unittest

import numpy as np

from radial import Patch
from reach import W, check, extend, local_contact, project, trim_bends
from reach_check import additions, edges
from slab import Sheet


class Reach(unittest.TestCase):
    def setUp(self):
        self.base = Patch(24, 8, np.full((10, 12), 800, "u2"))
        self.other = Sheet(0, 20, 4, np.full((22, 26), 101, "f"), 0)

    def test_project_common_rows_and_interpolate(self):
        raw = np.array([[8, 8, 8], [16, 16, 16], [24, 0, 320], [32, 32, 32]], "u2")
        s = project(Patch(3, 10, raw), 2)
        self.assertEqual((s.row, s.column), (2, 10 + 2 * W))
        np.testing.assert_array_equal(s.depth, [[1, 1, 1], [2.5, 0, 0], [4, 4, 4]])

    def test_intermediate_rows(self):
        self.other.depth[4:14:2] = 155
        self.assertEqual(check(self.base, self.other), (60, 60, 0))
        self.other.depth[5, 5] = 110
        self.assertEqual(check(self.base, self.other), (60, 59, 1))

    def test_cut_fault_and_keep_contact(self):
        self.other.depth[:, 14:16] = 122
        s = local_contact(self.base, self.other)
        self.assertTrue((s.depth[:, 12:] == 0).all())
        self.assertGreater(s.depth[5, 3], 0)
        self.assertEqual(self.other.depth[5, 14], 122)

    def test_no_support(self):
        self.other.depth[...] = 130
        self.assertIsNone(local_contact(self.base, self.other))
        self.other.row = 80
        self.assertIsNone(local_contact(self.base, self.other))
        self.assertEqual(check(self.base, self.other), (0, 0, 0))

    def test_reach_limited(self):
        s = local_contact(self.base, self.other, limit=3)
        self.assertTrue((s.depth[:, 19:] == 0).all())
        self.assertGreater(s.depth[6, 18], 0)

    def test_preserve_source_exactly(self):
        q = extend(self.base, [self.other])
        old, new = additions(self.base, q)
        self.assertEqual(old.sum(), 120)
        self.assertEqual(new.sum(), self.other.depth.size - 120)
        self.assertTrue((q.radius[new] == 808).all())
        q.radius[old] += 1
        with self.assertRaises(ValueError):
            additions(self.base, q)
        with self.assertRaises(ValueError):
            additions(q, self.base)

    def test_each_crossing_once(self):
        old = np.zeros((5, 5), bool)
        old[1:4, 1:4] = True
        xyz = np.stack(np.indices(old.shape), axis=-1)
        pairs = list(edges(old, ~old, xyz))
        self.assertEqual(sum(len(a) for a, b in pairs), 12)
        for a, b in pairs:
            self.assertTrue(old[tuple(a.T)].all())
            self.assertFalse(old[tuple(b.T)].any())
            self.assertTrue((abs(a - b).sum(axis=1) == 1).all())

    def test_trim_only_new_side_in_each_orientation(self):
        smooth = np.tile([10, 11, 12, 13, 14], (5, 1)).astype("f")
        bent = smooth.copy()
        bent[:, 3:] += 8
        for k in range(4):
            for data in (smooth, bent):
                g = np.rot90(data, k).copy()
                old = g <= 12
                trim_bends(g, old)
                want = data.copy()
                if data is bent:
                    want[:, 3] = 0
                np.testing.assert_array_equal(g, np.rot90(want, k))

    def test_half_row_projection_cannot_extrapolate(self):
        raw = np.full((5, 2), 800, "u2")
        s = project(Patch(1, 8, raw), 0)
        self.assertEqual(s.row, 1)
        self.assertEqual(s.depth.shape, (3, 2))
