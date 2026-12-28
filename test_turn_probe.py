import unittest

import numpy as np

from fork_witness import witness
from turn_probe import section


def winding():
    return np.array(
        [[[0, 10, 200], [100, 10, 200]], [[0, 30, 280], [100, 30, 280]]], float
    )


class TestWinding(unittest.TestCase):
    def test_intersects_bilinear_cell(self):
        q = np.array([[33, 20, 240], [5, 8, 200], [103, 34, 280], [-3, 24, 240]])
        np.testing.assert_allclose(section(winding(), q), [0, 2, 5, 5])

    def test_no_endpoint_extrapolation(self):
        q = np.array([[10, 10, 199], [100, 30, 281]])
        self.assertTrue(np.isinf(section(winding(), q)).all())

    def test_gaps_and_torn_edges(self):
        g = winding()
        q = np.array([[50, 10, 210]])
        g[:, 1, 0] = 300
        self.assertTrue(np.isinf(section(g, q)[0]))
        g = winding()
        g[1, 0] = -1
        self.assertTrue(np.isinf(section(g, q)[0]))
        self.assertTrue(np.isinf(section(g * 0, q)[0]))

    def test_reject_nonuniform_grid(self):
        g = winding()
        g[1, 0, 2] += 1
        with self.assertRaises(ValueError):
            section(g, np.array([[50, 10, 210]]))

    def test_winding_influence_is_bounded_and_symmetric(self):
        self.assertAlmostEqual(witness(0.2, -25, 25), 0.2)
        self.assertAlmostEqual(witness(0.3, -50, 10), -witness(-0.3, 50, -10))
        self.assertGreater(witness(0.6, -500, -500), 0)
        with self.assertRaises(ValueError):
            witness(0, np.inf, 1)
