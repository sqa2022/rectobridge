import unittest
from unittest.mock import patch

import numpy as np

from flank_check import audit
from flank_probe import predict
from flanks import predict_intervals, transfer
from overlap_inputs import neighbours


def samples():
    y, x = np.indices((200, 6)).reshape(2, -1)
    return np.column_stack((y, x, y + 12, x - 3)).astype(float)


class TransferTest(unittest.TestCase):
    def test_probe_translation_and_batching(self):
        a = samples()
        a = a[abs(a[:, 0] - 100) > 20]
        q = np.array([[98, 1], [110, 3]], float)
        pred = predict(a, q, 100, 0.2)
        np.testing.assert_allclose(pred, q + [12, -3], atol=1e-8)
        np.testing.assert_allclose(predict(a[::-1], q[:1], 100, 0.2), pred[:1])
        with self.assertRaises(ValueError):
            transfer(a, 100, 0.2, mode="unknown")

    def test_probe_hides_every_fourth_band(self):
        a = samples()
        a[:, 3] += np.sin(a[:, 0] / 6)
        valid = a[:, 0] // 40 == 1
        before = predict_intervals(a, 0.2, valid, predictor=predict)
        a[(a[:, 0] // 40) % 4 == 1, 2:] = np.nan
        after = predict_intervals(a, 0.2, valid, predictor=predict)
        np.testing.assert_allclose(before, after)
        self.assertTrue(np.isfinite(before[valid]).all())
        self.assertTrue(np.isnan(before[~valid]).all())

    def test_known_translation(self):
        a = samples()
        fit = transfer(a, 100, 0.2)
        np.testing.assert_allclose(
            fit([[98, 1], [110, 3]]), [[110, -2], [122, 0]], atol=1e-8
        )

    def test_affine_on_both_sides(self):
        a = samples()
        a[:, 3] += 0.1 * a[:, 0]
        keep = abs(a[:, 0] - 100) > 20
        fit = transfer(a[keep], 100, 0.2)
        expected = np.array([[107, 7.5], [117, 10.5]])
        error_mm = np.linalg.norm(fit([[95, 1], [105, 3]]) - expected, axis=1) * 0.2
        self.assertLess(error_mm.max(), 0.01)

    def test_masked_destinations_cannot_affect_predictions(self):
        a = samples()
        hidden = a[:, 0] // 40 == 2
        valid = hidden & (a[:, 1] < 4)
        pred = predict_intervals(a, 0.2, valid)
        a[hidden, 2:] += 1000
        self.assertTrue(np.isnan(pred[~valid]).all())
        np.testing.assert_allclose(pred[valid], predict_intervals(a, 0.2, valid)[valid])

    def test_requires_support_and_valid_mask(self):
        a = samples()
        with self.assertRaises(ValueError):
            transfer(a, 0, 0.2)
        with self.assertRaises(ValueError):
            predict_intervals(a, 0.2, np.ones(len(a), int))
        a[0, 1] = np.nan
        with self.assertRaises(ValueError):
            transfer(a, 100, 0.2)

    def test_reference_mismatch_fails(self):
        a = samples()
        r = {"matches": len(a), "evaluated": len(a), "eligible": "True", "affine_50": 0}
        with self.assertRaisesRegex(ValueError, "percentile"):
            audit(a, 0.2, np.ones(len(a)), r)
        r["evaluated"] -= 1
        with self.assertRaisesRegex(ValueError, "counts"):
            audit(a, 0.2, np.ones(len(a)), r)


class StreamTest(unittest.TestCase):
    def test_out_of_order_input(self):
        names = ["w003", "w002", "w004", "w001"]
        layout = {"origins": dict.fromkeys(names)}
        with (
            patch("overlap_inputs.stream", return_value=zip(names, names)),
            patch("overlap_inputs.decode", side_effect=lambda g, n, i, l: n),
        ):
            pairs = list(neighbours(None, "0139", layout, None))
        self.assertCountEqual(
            pairs, [("w002", "w001"), ("w003", "w002"), ("w004", "w003")]
        )

    def test_missing_sheet_rejected(self):
        layout = {"origins": dict.fromkeys(["w001", "w002"])}
        with (
            patch("overlap_inputs.stream", return_value=[]),
            self.assertRaises(ValueError),
        ):
            list(neighbours(None, "0139", layout, None))
