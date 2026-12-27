import unittest

import numpy as np

from fork import choose
from fork_plane import read_local, section
from fork_scans import ranges
from fork_score import count, ranked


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


class TestSections(unittest.TestCase):
    def test_xyz_roundtrip_and_order(self):
        pts = np.array([[120, 208, 64], [496, 208, 80], [500, 260, 80]])
        plane = section(pts)
        np.testing.assert_allclose(plane.world(plane.marks), pts, atol=1e-9)
        other = section(pts[[0, 2, 1]])
        np.testing.assert_allclose(plane.xyz, other.xyz[::-1, ::-1], atol=1e-9)
        array = np.broadcast_to(np.arange(160, dtype="f4"), (32, 110, 160))
        v = read_local(array, plane)
        self.assertAlmostEqual(v[2, 56, 18], 30, places=5)
        with self.assertRaises(ValueError):
            read_local(array[:4], plane)
        with self.assertRaises(ValueError):
            section(pts[[0, 1, 1]])

    def test_axial_and_range_budget(self):
        pts = np.array([[240, 260, 80], [740, 201, 80], [747, 315, 80]])
        plane = section(pts, axial=True)
        np.testing.assert_allclose(plane.world(plane.marks), pts, atol=1e-9)
        np.testing.assert_array_equal(plane.xyz[:, 0, 0, 2], np.arange(37, 44))
        self.assertEqual(
            sum((b - a) * 128**2 for _, _, (*_, a, b) in ranges()), 350568448
        )

    def test_benchmark_joins(self):
        for name, n, correct, top, size in [
            ("predictions", 78, 39, 32, 51),
            ("aligned", 78, 58, 45, 55),
            ("hundred", 100, 81, 57, 62),
        ]:
            rows = ranked(name)
            self.assertEqual(
                (len(rows), count(rows), count(rows[:size])), (n, correct, top)
            )
        extra = [r for r in rows if not r["one"] and r["confidence"] >= 0.35]
        self.assertEqual((len(extra), count(extra)), (8, 8))
        groups = {r["group"] for r in ranked("aligned")}
        unseen = [r for r in rows if r["group"] not in groups]
        self.assertEqual((len(unseen), count(unseen)), (96, 79))
