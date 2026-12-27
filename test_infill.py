"""The two-ended fit must preserve order, ignore hidden surfaces and export in XYZ."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if importlib.util.find_spec("torch"):
    import torch

    from brackets import contiguous, profile, store, surfaces
    from infill import WEIGHTS, inputs, load, position, predict
    from infill_study import cases, fold
    from train_infill import objective


@unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
class Infill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.net = load(WEIGHTS[23])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        mask = np.ones((17, 21), bool)
        mask[0, 0] = False
        y, x = np.nonzero(mask)
        pts = np.column_stack([x, y, 100 + 0 * x])
        self.rays = SimpleNamespace(
            origin=pts,
            direction=np.tile([0.0, 0.0, 1.0], (len(y), 1)),
            width=np.full(len(y), 32.0),
            mask=mask,
        )
        voxels = SimpleNamespace(at=lambda xyz: (xyz[:, 2] == 111).astype("u1"))
        self.bits = profile(voxels, self.rays)
        self.x = inputs(mask, self.rays.width, np.unpackbits(self.bits, axis=1))

    def test_profile_origin_and_sampling(self):
        sample = self.x[1, 1]
        self.assertEqual(sample[8 + 22], 1)
        self.assertEqual(sample[8 + 23], 0.5)
        self.assertEqual(sample[8 + 24], 0)
        self.assertEqual(self.x[0, 0].sum(), 0)
        with self.assertRaises(ValueError):
            inputs(self.rays.mask, self.rays.width, np.zeros((len(self.bits), 12)))

    def test_inverse_orientation(self):
        r = self.rays
        f, z, _ = predict(self.net, self.x, r.width, 2)
        back = self.x.copy()
        back[..., :81] = self.x[..., 80::-1]
        g, q, _ = predict(self.net, back, r.width, 2)
        np.testing.assert_allclose(f, g, atol=1e-6)
        np.testing.assert_allclose(z, 32 - q[:, ::-1], atol=2e-4)
        counts, empty, _ = predict(self.net, self.x, r.width, count_only=True)
        np.testing.assert_array_equal(f, counts)
        self.assertEqual(empty.shape, (len(self.bits), 0))

    def test_order_with_crossed_modes(self):
        p = np.zeros((3, 3, 65), "f4")
        p[:, [0, 1, 2], [63, 16, 12]] = 1
        w = np.array([8.1, 20, 109.0])
        z, c = position(p, w)
        self.assertTrue(
            (np.diff(np.column_stack([np.zeros(3), z, w]), axis=1) > 0).all()
        )
        self.assertTrue(((c >= 0) & (c <= 1)).all())
        p[:] = 0
        p[:, [0, 1, 2], [16, 32, 48]] = 1
        z, c = position(p, w)
        np.testing.assert_allclose(
            z, w[:, None] * np.array([0.25, 0.5, 0.75]), atol=0.0001
        )

    def test_count_ignores_missing_targets(self):
        score = torch.zeros(2, 4, 5, 6, requires_grad=True)
        y = torch.full((2, 5, 6, 3), float("nan"))
        k = torch.tensor([0, 2])
        y[1, :, :, 0] = 0.3
        pred = torch.zeros(2, 3, 65, 5, 6, requires_grad=True)
        x = torch.ones(2, 83, 5, 6)
        loss = objective(x, y, k, pred, score)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.all(pred.grad[0] == 0))
        self.assertTrue(torch.all(pred.grad[1, 1:] == 0))
        self.assertGreater(float(score.grad[0].abs().sum()), 0)

    def test_screen_and_geometry(self):
        m = np.zeros((15, 20), bool)
        m[:10, :11] = True
        m[11:, 16:] = True
        self.assertEqual(contiguous(m).sum(), 110)
        r = self.rays
        q = np.full((len(r.width), 1), 11)
        points, kept = next(
            surfaces(r.origin, r.direction, r.mask, q, np.ones_like(q), 0.6)
        )
        np.testing.assert_array_equal(kept, r.mask)
        self.assertTrue((points[kept, 2] == 111).all())
        self.assertTrue((points[~kept] == -1).all())

    def test_example_has_only_observable_data(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "example.npz"
            store(path, self.rays, self.bits, include_geometry=True)
            with np.load(path) as p:
                self.assertEqual(
                    set(p.files), {"data", "mask", "width", "origin", "direction"}
                )
                np.testing.assert_array_equal(p["origin"], self.rays.origin)
            with self.assertRaises(FileExistsError):
                store(path, self.rays, self.bits)

    def test_separation(self):
        seen = set()
        for _, (a, b) in cases():
            self.assertNotIn((a, b), seen)
            seen.add((a, b))
            start = fold(a, b)
            self.assertTrue(set(range(start, start + 13)).isdisjoint(range(a, b + 1)))
        self.assertEqual(len(seen), 87)
        with self.assertRaises(ValueError):
            fold(25, 50)
