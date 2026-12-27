"""Check geometry, input isolation, review and the training operator."""

import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch

    from grid_study import study
    from native_grid import (
        CHORDS,
        apply,
        estimate,
        features,
        fit,
        gather,
        load,
        review_order,
        view,
    )
    from train_grid import criterion
    from winding import initialize


class Plane:
    def at(self, points):
        return (np.abs(points[..., 2] - 100) < 0.5).astype("f4")


@unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
class Grid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.net = load()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        y, x = np.indices((4, 5), dtype="f4")
        self.controls = np.stack((200 + 164 * x, 200 + 164 * y, 100 + 0 * y), axis=-1)
        self.base, self.valid, self.pins = initialize(self.controls, 8)

    def test_support_and_order(self):
        lines = gather(Plane(), self.base, self.valid)
        np.testing.assert_array_equal(lines[0, :, :, 28], 5)
        np.testing.assert_array_equal(lines[1, -1], 0)
        np.testing.assert_array_equal(lines[2, :, -1], 0)
        self.assertEqual((lines > 0).sum(), self.valid.size * 3 - sum(self.valid.shape))
        x, n = features(self.base, self.valid, self.pins, lines)
        self.assertEqual(x.shape[-1], 291)
        np.testing.assert_allclose(n[..., 2], 1)
        np.testing.assert_array_equal(x[..., 286].numpy(), self.pins)
        for tr, rot, rev in (
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ):
            y = view(x, rot, tr, rev)[0].permute(1, 2, 0)
            z = view(y, rot, tr, rev)[0].permute(1, 2, 0)
            torch.testing.assert_close(x, z)

    def test_exact_edits(self):
        y, x = np.indices(self.valid.shape, dtype="f4")
        h = np.sin(y / 8 * np.pi) + np.sin(x / 8 * np.pi)
        h[self.pins] = 0
        z = np.stack([h] + [np.roll(h, -k, axis=a) - h for a, k in CHORDS])
        height = fit(
            self.valid, self.pins, z, np.ones_like(z), {(1, 1): float(h[1, 1])}
        )
        np.testing.assert_allclose(height, h, atol=0.0003)
        b = fit(self.valid, self.pins, z, np.ones_like(z), {(1, 1): -4, (3, 2): 9})
        self.assertEqual(b[1, 1], -4)
        self.assertEqual(b[3, 2], 9)
        self.assertTrue(np.all(b[self.pins] == 0))
        for key in [(0, 0), (-1, 5), (6, 33)]:
            with self.assertRaises(ValueError):
                fit(self.valid, self.pins, z, np.ones_like(z), {key: 4})

    def test_missing_controls(self):
        self.controls[1, 2] = -1
        base, v, k = initialize(self.controls, 8)
        x, n = features(base, v, k, gather(Plane(), base, v))
        z, w = estimate(self.net, x)
        update = apply(base, v, n, fit(v, k, z, w))
        np.testing.assert_array_equal(update[~v], -1)
        np.testing.assert_array_equal(update[k], base[k])
        order = list(review_order(v, k, w, 5))
        self.assertEqual(len(order), 5)
        for i, (y, x) in enumerate(order):
            self.assertTrue(v[y, x] and not k[y, x])
            for r, c in order[:i]:
                self.assertGreater(max(abs(y - r), abs(x - c)), 5)

    def test_no_hidden_labels_in_forecast(self):
        x, n = features(
            self.base, self.valid, self.pins, gather(Plane(), self.base, self.valid)
        )
        z, w = estimate(self.net, x)
        depth = fit(self.valid, self.pins, z, w)
        before = apply(self.base, self.valid, n, depth)
        other = self.base.copy()
        other[~self.pins, 2] += 10
        for ref in (self.base, other):
            rows = list(study(56, ref, self.controls, z, w, depth))
            count = {
                r["hidden"]
                for r in rows
                if r["method"] in {"before", "random", "priority"}
            }
            self.assertEqual(len(count), 1)
        np.testing.assert_array_equal(
            before, apply(self.base, self.valid, n, fit(self.valid, self.pins, z, w))
        )

    def test_skip_edited_neighborhood(self):
        spread = np.ones((5, *self.valid.shape))
        spread[:, 10, 10] = 1000
        picks = list(review_order(self.valid, self.pins, spread, 5, {(10, 10): 3}))
        self.assertEqual(len(picks), 5)
        for y, x in picks:
            self.assertGreater(max(abs(y - 10), abs(x - 10)), 5)

    def test_loss_masks_unknown(self):
        pred = torch.zeros(2, 10, 8, 8, requires_grad=True)
        y = torch.ones(2, 8, 8)
        y[:, 3:5, :] = float("nan")
        loss = criterion(pred, y, torch.zeros_like(y))
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.all(pred.grad[:, :, 3:5, :] == 0))
