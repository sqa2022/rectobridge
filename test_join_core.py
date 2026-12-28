import importlib.util
import os
import unittest

import numpy as np

from flank_local import predict
from flanks import predict_intervals


class LocalFitTests(unittest.TestCase):
    def test_translation_and_mask(self):
        y, x = np.indices((250, 18)).reshape(2, -1)
        data = np.column_stack([y, x, y + 12, x - 7]).astype(float)
        mask = (y // 40 == 2) & (x % 3 == 0)
        expected = data[mask, 2:].copy()
        data[y // 40 == 2, 2:] = np.nan
        out = predict_intervals(data, 0.2, mask, predictor=predict)
        np.testing.assert_allclose(expected, out[mask], atol=1e-8)
        self.assertTrue(np.isnan(out[~mask]).all())

    def test_all_same_fold_hidden_and_bounded_change(self):
        y, x = np.indices((410, 12)).reshape(2, -1)
        data = np.column_stack([y, x, y + np.sin(y / 9), x - 3 + 0.2 * np.cos(y / 15)])
        mask = y // 40 == 5
        plain = predict_intervals(data, 0.2, mask)
        local = predict_intervals(data, 0.2, mask, predictor=predict)
        change = np.linalg.norm(local[mask] - plain[mask], axis=1) * 0.2
        self.assertGreater(change.max(), 0)
        self.assertLessEqual(change.max(), 0.1 * np.exp(-0.5))
        data[(y // 40) % 4 == 1, 2:] += 333
        replay = predict_intervals(data, 0.2, mask, predictor=predict)
        np.testing.assert_array_equal(local, replay)


@unittest.skipUnless(importlib.util.find_spec("windingjoin"), "requires Winding Join")
class InteriorTests(unittest.TestCase):
    def test_stop_inconsistent_or_distant(self):
        from chain_core import core_guard, patch

        core_guard(0.99, [[0.6, 0.7], [0.3, 0.4]])
        core_guard(0.70, [[0.7, 0.94], [0.3, 0.4]])
        for stats in ([[0.4, 0.99], [0.2, 0.8]], [[0.9, 0.89], [0.3, 0.6]]):
            with self.assertRaises(patch.JoinRejected):
                core_guard(0.97, stats)

    @unittest.skipUnless(
        os.environ.get("RADIAL_DISTANCE"), "requires point-to-face library"
    )
    def test_true_point_distances(self):
        from windingjoin.geometry import Grid

        from chain_core import coverage

        def sheet(z):
            y, x = np.indices((24, 32))
            points = np.stack([100 + 12 * x, 100 + 12 * y, z + 0 * x], -1).astype("f")
            return Grid(str(z), points, np.ones(y.shape, bool), 12, (1, 1), 0.11)

        lib = os.environ["RADIAL_DISTANCE"]
        for gap, expected in [(4, [1, 1]), (17, [0, 1]), (28, [0, 0])]:
            self.assertEqual(coverage(sheet(100), sheet(100 + gap), lib), expected)
