import os
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from paired_fibres import compare, sample_pairs
from rim import Refinement, anchored
from rim_check import hide, missing
from rim_faces import certify
from rim_support import CAUTION, FIRST, PAPER, SECOND, WINDING, annotate, caution


def grid(side=24):
    y, x = np.indices((side, side), dtype="f4")
    return np.stack((100 + x * 16, 100 + y * 16, x * 0 + 100), axis=2)


@unittest.skipUnless(os.getenv("RIM_LIB"), "Set RIM_LIB to the compiled kernel")
class GridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = Refinement(os.environ["RIM_LIB"])

    def test_plane_is_fixed(self):
        q = grid()
        out, added = self.kernel.refine(q, 16)
        assert_array_equal(out[::2, ::2], q)
        assert_array_equal(out[1::2, 1::2], (q[:-1, :-1] + q[1:, 1:]) / 2)
        self.assertFalse(added.any())

    def test_two_layers_and_unrecovered_core(self):
        q = grid(50)
        hidden = hide(np.ones(q.shape[:2], bool))
        passes, d = missing(self.kernel, 16, q, hidden)
        self.assertEqual(hidden.sum(), 48)
        self.assertEqual((passes == 1).sum(), 24)
        self.assertEqual((passes == 2).sum(), 16)
        self.assertLess(d.max(), 1e-4)

    def test_split_sheets_do_not_vote_across_gap(self):
        q = grid()
        q[:, 12] = -1
        q[:, 13:, 2] += 50
        out, added = self.kernel.refine(q, 16)
        self.assertFalse(added.any())
        self.assertTrue((out[:, 23:26] == -1).all())

    def test_anchored_respects_diagonal(self):
        q = grid()
        q[4, 4, 2] += 6
        out, _ = anchored(self.kernel, q, 16)
        assert_array_equal(out[::2, ::2], q)
        assert_array_equal(out[1::2, 1::2], (q[:-1, :-1] + q[1:, 1:]) / 2)
        self.assertEqual(out[7, 7, 2], 103)
        self.assertEqual(out[7, 9, 2], 100)
        self.assertEqual(certify(q, out), (24 * 24, 2 * 23 * 23))
        out[7, 7, 2] -= 1
        with self.assertRaises(ValueError):
            certify(q, out)

    def test_subdivision_preserves_holes(self):
        q = grid(150)
        q[110:140, 45:62] = -1
        out, _ = anchored(self.kernel, q, 16)
        self.assertTrue((out[240, 100] == -1).all())
        self.assertEqual(out[-2, -2, 2], 100)

    def test_invalid_inputs(self):
        for q, p in [(grid(1), 16), (grid(), 0), (grid() * np.nan, 16)]:
            with self.assertRaises(ValueError):
                self.kernel.refine(q, p)


class SupportTest(unittest.TestCase):
    def test_corner_flags_survive_subdivision(self):
        mark = np.array([[1, 4], [0, 0]], "u1")
        growth = np.array([[0, 0], [1, 2]], "u1")
        z = np.ones((3, 3))
        flags = annotate(mark, mark > 0, growth, z, np.eye(3, dtype=bool))
        self.assertEqual(flags[0, 1], PAPER | WINDING)
        self.assertEqual(flags[1, 1], PAPER | WINDING | FIRST | SECOND | CAUTION)
        self.assertEqual(flags[2, 1], FIRST | SECOND)
        with self.assertRaises(ValueError):
            annotate(mark, z[:2, :2] > 0, growth, z, z > 0)

    def test_numbering_alerts(self):
        z = np.array([0, 27199, 27200, 28999, 32001, 41000])
        assert_array_equal(caution("PHerc0332", 13, z), [1, 1, 0, 0, 0, 0])
        assert_array_equal(caution("PHerc0332", 39, z), [0, 0, 0, 0, 1, 1])
        assert_array_equal(caution("PHercParis4", 69, z), [1, 1, 1, 1, 0, 0])
        assert_array_equal(caution("PHercParis4", 86, z), [1, 1, 1, 1, 1, 0])
        self.assertFalse(caution("PHerc0139", 86, z).any())

    def test_paired_denominator(self):
        def output(kept):
            return {
                "per_fibre": [
                    [str(i), n, n, *[k] * 8]
                    for i, (n, k) in enumerate(zip([10, 30, 5], kept))
                ],
                "samples": 45,
                "fibres": 3,
            }

        a, b = output([2, 12, 5]), output([4, 11, 0])
        r = next(compare(a, b, exclude={"2"}))
        self.assertEqual(r["samples"], 40)
        assert_allclose(r["delta_pp"], 2.5)
        self.assertEqual((r["better"], r["worse"]), (1, 1))
        b["per_fibre"].reverse()
        with self.assertRaises(ValueError):
            sample_pairs(a, b)
