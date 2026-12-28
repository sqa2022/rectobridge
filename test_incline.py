import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from incline import export, frame, grid, inputs, predict
from incline_blocks import seeds
from incline_train import augment, loss, model, slopes, split, weights
from march_local import March
from repair import read_mesh


class InclineTest(unittest.TestCase):
    def test_vertical_and_oblique(self):
        z, y, x = np.ogrid[:96, :96, :96]
        p = np.full(3, 192.0)
        for v, n in (
            (np.broadcast_to(z == 48, (96,) * 3), [0, 0, 1]),
            (np.broadcast_to(abs(x + y - 96) < 2, (96,) * 3), [1, 1, 0]),
        ):
            r = frame(v, p)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-5)
            self.assertGreater(abs(n @ r[:, 0]) / np.linalg.norm(n), 0.98)
            self.assertAlmostEqual(np.linalg.det(r), 1.0, places=5)
        with self.assertRaises(ValueError):
            frame(v, p * 0)

    def test_visible_component_and_export(self):
        mask = np.ones((41, 41), bool)
        mask[:, 12:14] = False
        d = np.full(mask.shape, 130.0)
        point = np.array([600, 800, 1024])
        g = grid(point, np.eye(3), d, mask)
        self.assertEqual(g.shape, (41, 27, 3))
        np.testing.assert_array_equal(g[20, 6], [602, 800, 1024])
        with TemporaryDirectory() as dr:
            path = Path(dr) / "test.tifxyz"
            export(path, g, "PHerc0175A")
            saved, meta = read_mesh(path, native=False)
            np.testing.assert_array_equal(saved, g)
            self.assertEqual(meta["scale"], [0.125, 0.125])
        mask[:, 20] = False
        self.assertIsNone(grid(point, np.eye(3), d, mask))
        d[:] = np.nan
        with self.assertRaises(ValueError):
            grid(point, np.eye(3), d, mask)

    def test_seeds_bypass_wide_peaks(self):
        v = np.zeros((320, 320, 320), np.uint8)
        v[:, :, 80:82] = 1
        v[:, :, 128:140] = 1
        picked = list(seeds(v))
        self.assertEqual(len(picked), 36)
        self.assertTrue(all(r[0] == 322 for r in picked))
        self.assertFalse(list(seeds(v * 0)))
        with self.assertRaises(ValueError):
            list(seeds(v, 0))

    def test_exclusion(self):
        z = np.arange(5376, 9984)
        counts = np.zeros_like(z)
        for k in range(3):
            train, test = split(z, k)
            counts += test
            self.assertFalse((train & test).any())
            near = np.minimum(abs(z - z[test][0]), abs(z - z[test][-1]))
            self.assertTrue(np.all(near[train] > 416))
        self.assertTrue(np.all(counts == 1))
        with self.assertRaises(ValueError):
            split([0], 1)

    def test_diagonal_gradients(self):
        z = torch.zeros(1, 41, 41)
        z[0, 20:22, 20:22] = torch.tensor([[0.0, 8.0], [16.0, 32.0]])
        x, y = slopes(z, torch.tensor([[[0.04, 0.01], [0.01, 0.04]]]))
        torch.testing.assert_close(x, torch.tensor([[1.0, 2.0]]))
        torch.testing.assert_close(y, torch.tensor([[3.0, 2.0]]))

    def test_no_label_mutation_and_finite_step(self):
        image = torch.zeros(3, 32, 41, 41)
        image[:, 25] = 1
        h = torch.zeros(3, 41, 41)
        t = torch.ones(3, 4, 6)
        g = t[:, :, 1:3] / 160
        net = model()
        sample = augment((image, h, t, g), [1, 2], np.random.default_rng(13))
        loss(net, sample).backward()
        self.assertTrue((t == 1).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_passes_through_zero_correction(self):
        net = model()
        x = np.zeros((1, 41, 41, 32), "f")
        h = np.ones((1, 41, 41), "f")
        with TemporaryDirectory() as dr:
            path = Path(dr) / "params.npz"
            np.savez(
                path,
                **{k: np.zeros_like(t.numpy()) for k, t in net.state_dict().items()},
            )
            np.testing.assert_array_equal(predict(weights(path), x, h), h)

    @unittest.skipUnless(os.getenv("MARCH_LIB"), "Compile the march library")
    def test_no_contrast_and_one_plane(self):
        lib = March(os.environ["MARCH_LIB"])
        v = np.zeros((96, 96, 96), "u1")
        p = np.full(3, 192.0)
        self.assertFalse(inputs(lib, v, p)[0][:, :, 25].any())
        v[:, :, 48] = 1
        f, d, _ = inputs(lib, v, p)
        self.assertTrue(f[20, 20, 25])
        self.assertEqual(d[20, 20], 128)
