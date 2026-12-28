import unittest

import numpy as np

from cavity import restore


class TestCavity(unittest.TestCase):
    def test_sloped_plane_and_missing_donors(self):
        y, x = np.indices((18, 14))
        original = 32 + 2 * y - 0.5 * x
        missing = abs(y - 9) + abs(x - 7) < 5
        broken = np.where(missing, 0, original)
        a, b = restore(broken, broken, missing)
        np.testing.assert_equal(a, original[missing])
        np.testing.assert_equal(a, b)
        self.assertFalse(broken[missing].any())

    def test_measured_bend(self):
        y, x = np.indices((14, 14))
        inside = (y > 0) & (x > 0) & (x < 13) & (y < 13)
        broken = np.where(inside, 0, 31.0)
        target = 31 + 6 * np.sin(y * np.pi / 13) * np.sin(x * np.pi / 13)
        a, b = restore(broken, target, inside)
        self.assertLess(abs(b - target[inside]).max(), 1)
        self.assertGreater(abs(a - target[inside]).max(), 5)

    def test_single_point_and_distant_outlier(self):
        h = np.full((3, 3), 30.0)
        h[1, 1] = 0
        prior, new = restore(h, np.full_like(h, 500.0), h == 0)
        np.testing.assert_equal(prior, [30])
        np.testing.assert_equal(new, prior)

    def test_requires_real_boundary(self):
        t = np.zeros((5, 5))
        q = np.zeros_like(t, bool)
        q[2, 2] = True
        for mask in (t == 0, q, ~q):
            with self.assertRaises(ValueError):
                restore(t, t, mask)
        with self.assertRaises(ValueError):
            restore(t + 1, t, q)
