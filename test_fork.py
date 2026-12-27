import unittest

import numpy as np

from fork import choose


def bend():
    x = np.arange(120)
    peak = 18 + 17 * (1 - np.cos(np.pi * x / 88)) / 2
    y = np.arange(67)[:, None]
    strip = sum(np.exp(-(((y - peak - offset) / 2) ** 2)) for offset in [-16, 0, 16])
    return np.tile(strip, (7, 1, 1)), np.array([[0, 18], [88, 35], [88, 19]])


class TestFork(unittest.TestCase):
    def test_curved_not_nearest(self):
        v, m = bend()
        d = choose(v, m)
        self.assertGreater(d.score, 0)
        self.assertLess(abs(d.curves[0, 88] - 35), 2)
        self.assertEqual(d.curves.shape, (3, 120))

    def test_no_endpoint_preference(self):
        v, m = bend()
        m[-1, 0] -= 5
        a = choose(v, m)
        b = choose(v, m[[0, 2, 1]])
        self.assertAlmostEqual(a.score, -b.score)
        self.assertAlmostEqual(a.confidence, b.confidence)
        np.testing.assert_allclose(a.curves, b.curves[[0, 2, 1]])
        mirrored = choose(v[:, ::-1], abs(m - [0, 66]))
        self.assertAlmostEqual(a.score, mirrored.score, places=5)

    def test_flat_symmetric_and_invalid(self):
        v, m = bend()
        m[0, 1] = 27
        d = choose(np.zeros_like(v), m)
        self.assertEqual(d.score, 0)
        for bad in [
            m - 1,
            m[[0, 1, 1]],
            m[::-1],
            np.full_like(m, np.inf, dtype=float),
            m[:1],
        ]:
            with self.assertRaises(ValueError):
                choose(v, bad)
