import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rim import Refinement
from winding_fusion import bend, corrected, labels, patches
from winding_match import DEPTH, MATCH, match, normals, spool


def plane(z, width=15):
    y, x = np.indices((width, width), dtype="f4")
    return np.stack((100 + x * 72, 100 + y * 72, z + x * 0), axis=2)


def lookup(primary, *queries):
    with tempfile.TemporaryDirectory() as folder:
        active = Path(folder)
        spool(active, 22, primary)
        for i, q in enumerate(queries):
            spool(active, i, q, query=True)
        return match(active, [q.shape[:2] for q in queries])


class TestWindings(unittest.TestCase):
    def test_slab_halo_and_chart_order(self):
        above, below = lookup(plane(DEPTH - 4), plane(DEPTH + 4), plane(DEPTH - 7))
        self.assertFalse(above["gap"][3, 4])
        self.assertEqual(above["turn"][3, 4], 22)
        self.assertEqual(above["offset"][3, 4], 8)
        self.assertEqual(below["offset"][3, 4], -3)

    def test_close_wrong_layer_and_empty_slab(self):
        far, close = lookup(plane(50), plane(1299), plane(82))
        self.assertTrue(far["gap"].all())
        self.assertFalse(close["gap"][2, 2])
        self.assertFalse(close["turn"].any())

    def test_perpendicular_tangents(self):
        second = plane(100)
        second[:, :, [0, 2]] = second[:, :, [2, 0]]
        second[:, :, 0] += 72 * 3
        second[:, :, 2] -= 72 * 3
        (a,) = lookup(plane(100), second)
        self.assertFalse(a["gap"][2, 3])
        self.assertEqual(a["turn"][2, 3], 0)

    def test_reversed_parameterisation(self):
        chart = plane(108)[:, ::-1]
        (p,) = lookup(plane(100), chart)
        self.assertEqual(p["offset"][7, 7], -8)
        out = corrected(chart, p, labels(p))
        self.assertTrue(100 < out[7, 7, 2] < 102)

    def test_anchor_only_chooses_existing_turns(self):
        p = np.zeros((31, 31), MATCH)
        p["turn"][10, 10] = 12
        p["turn"][5, 4:7] = 10
        self.assertEqual(labels(p)[10, 10], 10)
        self.assertEqual(labels(p)[16, 16], 12)
        self.assertEqual(set(np.unique(labels(p))), {0, 10, 12})
        self.assertEqual(labels(p)[21, 21], 0)

    def test_plane_stays_flat_around_holes(self):
        g = plane(140)
        g[5:7, :3] = -1
        assert_array_equal(g, bend(g))
        self.assertFalse(normals(g)[5, 2].any())

    def test_shift_is_normal_and_bounded(self):
        g = plane(100)
        g[7, 7, 2] += 30
        delta = bend(g) - g
        self.assertLess(delta[7, 7, 2], 0)
        self.assertLessEqual(np.max(np.linalg.norm(delta, axis=-1)), 7.001)
        assert_allclose(np.cross(delta, normals(g)), 0, atol=1e-4)

    def test_no_anchors_leave_a_gap(self):
        p = np.zeros((9, 9), MATCH)
        p["gap"] = True
        self.assertFalse(list(patches(plane(100, 9), p, None, None)))

    @unittest.skipUnless(os.getenv("RIM_LIB"), "Requires the Rim library")
    def test_patch_round_trip(self):
        g = plane(100)
        p = np.zeros(g.shape[:2], MATCH)
        p["turn"] = 11
        p["turn"][6:9, 6:9] = 0
        p["gap"][6:9, 6:9] = True

        class Contact:
            @staticmethod
            def fit(q):
                a = q.copy()
                a[4, 4, 2] += 1
                return a

        [(number, chart, support, box)] = patches(
            g, p, Refinement(os.environ["RIM_LIB"]), Contact()
        )
        self.assertEqual(number, 11)
        self.assertEqual(chart[4, 4, 2], 104)
        self.assertEqual(support[4, 4], 4)
        self.assertEqual(support[0, 0], 3)
        assert_array_equal(chart[0, 0], g[box][0, 0])
        self.assertEqual(chart.shape, (9, 9, 3))
