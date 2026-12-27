"""Checks for registration, direction, masking and target-free inference."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adjacent import features, mesh, nearest, prioritise, probes, select, signal
from crossings import depth, triangles
from layer_test import record
from layers import ALL, DEV, TEST, TRAIN, load, store
from two_steps import shift


def plane(z, side=13):
    y, x = np.mgrid[:side, :side].astype("f4")
    return np.stack([100 + 20 * x, 100 + 20 * y, z + np.zeros_like(x)], axis=-1)


class Stripes:
    def at(self, xyz):
        return np.isin(xyz[..., 2], [99, 100, 101, 112, 113, 114, 126, 127]).astype(
            "f4"
        )


class Crossings(unittest.TestCase):
    def test_second_profile_origin_follows_first_prediction(self):
        line = np.tile(np.arange(-19, 91), (3, 1))
        window, origin = shift(line, np.array([1.1, 17.8, 45.0]))
        np.testing.assert_array_equal(origin, [1, 18, 45])
        np.testing.assert_array_equal(window[:, 19], origin)
        np.testing.assert_array_equal(window[:, -1], origin + 45)

    def test_winding_direction_and_sampling(self):
        ok, p, n = probes(plane(100))
        self.assertEqual(int(ok.sum()), 81)
        np.testing.assert_allclose(n[:, 2], 1)
        profile = features(Stripes(), p, n)
        self.assertEqual(profile.shape, (81, 65))
        np.testing.assert_array_equal(nearest(profile), 13)
        self.assertTrue(np.all(profile[:, 32] == 1))
        np.testing.assert_array_equal(nearest(np.zeros_like(profile)), 13)

    def test_two_surfaces_and_opposite_winding(self):
        p = np.array([[105, 106, 100], [122, 121, 110], [102, 119, 69], [111, 111, 80]])
        n = np.array([[0.0, 0, 1]] * 4)
        stacked = np.vstack(
            [plane(125, 3), np.full((1, 3, 3), -1), plane(115, 3)[::-1]]
        )
        np.testing.assert_allclose(depth(p, n, stacked), [15, 5, np.inf, 35])
        self.assertTrue(np.isinf(depth(p, -n, stacked)).all())

    def test_sloping_sheet(self):
        g = plane(200)
        g[..., 2] += 0.5 * (g[..., 0] - 100)
        d = depth(
            np.array([[110.0, 111.0, 180.0]]), np.array([[0.6, 0, 0.8]]), g, limit=55
        )
        np.testing.assert_allclose(d, [50])

    def test_torn_and_missing_cells(self):
        g = plane(120, 2)
        self.assertEqual(len(triangles(g)), 2)
        g[0, 0, 0] += 88
        self.assertEqual(len(triangles(g)), 0)
        g[0, 0] = -1
        self.assertTrue(
            np.isinf(depth(np.array([[119, 119, 100]]), np.array([[0, 0, 1]]), g)).all()
        )

    def test_export_drops_islands_and_jumps(self):
        mask, p, n = probes(plane(100))
        keep = np.zeros(len(p), bool)
        keep[[0, 1, 9, 10, -1]] = True
        q = mesh(p, n, mask, np.full(len(p), 13), keep)
        self.assertEqual((q[..., 2] > 0).sum(), 4)
        self.assertTrue((q[q[..., 2] > 0, 2] == 113).all())
        p[0, 0] += 120
        q = mesh(p, n, mask, np.full(len(p), 13), keep)
        self.assertTrue((q == -1).all())

    def test_rank_stability_and_boundaries(self):
        mask, _, _ = probes(plane(100))
        confidence = np.ones(int(mask.sum()), "f4")
        s = prioritise(mask, confidence)
        np.testing.assert_allclose(s, 1, atol=1e-6)
        keep = select(confidence, 0.25)
        self.assertEqual(int(keep.sum()), 21)
        self.assertTrue(keep[:21].all())
        with self.assertRaises(ValueError):
            select(confidence, 0)

    def test_profile_cache_has_no_target_and_rejects_other_meshes(self):
        src = plane(100)
        _, p, n = probes(src)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "example.npz"
            with patch("adjacent.Surface", return_value=Stripes()):
                values = signal(src, p, n, None, path)
            with np.load(path) as data:
                self.assertEqual(set(data.files), {"source", "counts"})
            with patch("adjacent.Surface", side_effect=AssertionError("network")):
                np.testing.assert_array_equal(values, signal(src, p, n, None, path))
                with self.assertRaises(ValueError):
                    signal(src + 1, p, n, None, path)

    def test_counts_roundtrip(self):
        mask, p, n = probes(plane(100))
        features0 = features(Stripes(), p, n)
        y = depth(p, n, plane(110))
        with tempfile.TemporaryDirectory() as temp:
            store(Path(temp), 58, mask, features0, y)
            a, m, d = load(Path(temp), 58)
        for b, c in ((a, features0), (m, mask), (d, y)):
            np.testing.assert_array_equal(b, c)

    def test_misses_remain_in_denominator(self):
        row = record(
            58,
            "step",
            100,
            np.array([np.inf, 7, 20, 3]),
            np.array([2, 8, 11, 6]),
            np.ones(4, bool),
        )
        self.assertEqual(
            [row[k] for k in ("attempts", "hits", "within2", "over6", "capped_sum")],
            [4, 3, 1, 1, 28],
        )

    def test_separate_pairs_and_test_targets(self):
        self.assertEqual(len(set(ALL)), 29)
        train_segments = set(TRAIN) | {i + 1 for i in TRAIN}
        self.assertFalse(train_segments.intersection(set(TEST) | {i + 1 for i in TEST}))
        self.assertNotIn(DEV, TEST)

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "install PyTorch for model inference"
    )
    def test_bundled_model_and_odd_grid(self):
        from next_layer import predict, read_model

        mask, p, n = probes(plane(100))
        dist, score = predict(read_model(), features(Stripes(), p, n), mask)
        self.assertEqual(len(p), len(dist))
        self.assertTrue(((dist >= 1) & (dist <= 45)).all())
        self.assertTrue(((score > 0) & (score <= 1)).all())
