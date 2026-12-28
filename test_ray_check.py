import unittest

import numpy as np

from ray_check import Rays, triangles


def plane(z=10, width=10):
    return np.array(
        [[[0, 0, z], [width, 0, z]], [[0, width, z], [width, width, z]]], float
    )


class TestRayIntersection(unittest.TestCase):
    def test_diagonal_edges_outside_and_dot_gate(self):
        pts = np.array(
            [
                [0, 0, 10],
                [0, 7, 12],
                [4, 6, 9],
                [10, 10, 14],
                [11, 11, 10],
                [3, 4, 12],
                [6, 7, 16],
                [3, 3, 16.2],
            ]
        )
        norm = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
        norm[2] *= -1
        norm[5] = [1, 0, 0]
        r = Rays([("a", pts, norm)])
        r.measure(plane())
        np.testing.assert_allclose(r.best, [0, 2, 1, 4, np.inf, np.inf, 6, np.inf])
        self.assertEqual(
            next(iter(r.results())),
            {"id": "a", "n": 8, "at2": 3, "at3": 3, "at6": 5, "single3": 3},
        )

    def test_move_both_patch_and_probe(self):
        p = np.array([[1, 2, 12], [5, 5, 10]])
        n = np.tile([0, 0, 1], (2, 1))
        offset = np.array([4096, 12400, 8000])
        r = Rays([("a", p, n), ("b", p + offset, n)])
        r.measure(plane())
        r.measure(plane() + offset)
        np.testing.assert_equal(r.best, [2, 0, 2, 0])
        np.testing.assert_equal(r.single, [2, 2])

    def test_missing_and_torn_faces(self):
        r = Rays([("a", np.array([[1, 1, 10]]), np.array([[0, 0, 1]]))])
        bad = plane()
        bad[1, 1] = -1
        r.measure(bad)
        r.measure(plane(width=45.1))
        self.assertTrue(np.isinf(r.best[0]))
        r.measure(plane(width=45))
        self.assertEqual(r.best[0], 0)

    def test_union_is_not_continuity(self):
        p = np.array([[1, 1, 10], [41, 1, 10]])
        r = Rays([("a", p, np.array([[0, 0, 1], [0, 0, 1]]))])
        r.measure(plane())
        r.measure(plane() + [40, 0, 0])
        np.testing.assert_equal(r.best, [0, 0])
        self.assertEqual(r.single[0], 1)

    def test_oblique_ray(self):
        a, b, c = (
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[2.0, 0.0, 0.0]]),
            np.array([[0.0, 2.0, 0.0]]),
        )
        n = np.array([[0.3, 0.4, np.sqrt(0.75)]])
        p = a + 0.2 * b + 0.6 * c - 1.7 * n
        i, t = triangles(p, n, a, b, c)
        np.testing.assert_equal(i, [0])
        np.testing.assert_allclose(t, [1.7])
        self.assertEqual(len(triangles(p, n, a, b, b)[0]), 0)
