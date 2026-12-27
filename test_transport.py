"""Geometry, uncertainty, masking and sampling invariants of the transport solver."""

import importlib.util
import unittest

import numpy as np

from test_winding import Wave, lattice

if importlib.util.find_spec("torch"):
    import torch

    from paired_cases import centers, layouts
    from train_transport import jitter, likelihood
    from transport import EDGES, collar, constraints, integrate, load, trace, undo_view


@unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.model = load()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_recover_quadratic(self):
        row, col = np.indices((12, 19), dtype="f4")
        height = col * (row + col) / 90
        measurements = [height]
        for axis, h in EDGES:
            measurements.append(np.roll(height, -h, axis) - height)
        k = col == 0
        a = np.array(measurements)
        est = integrate(a, np.ones_like(a), k, ~k)
        np.testing.assert_allclose(est, height, atol=0.0003)

    def test_no_chords_over_unknown_cells(self):
        k = np.zeros((7, 8), bool)
        k[:, 0] = True
        s = ~k
        s[:, 2:4] = False
        vals = np.zeros((5, 7, 8), "f4")
        ids = np.where(s)[1] >= 4
        lap, _ = constraints(vals, np.ones_like(vals), k, s)
        self.assertEqual(lap[~ids][:, ids].nnz, 0)

    def test_weight_shifts_solution(self):
        k = np.array([[True, False]])
        val = np.zeros((5, 1, 2), "f4")
        val[0, 0, 1] = 4
        noise = np.ones_like(val)

        def solve(scale):
            noise[2, 0, 0] = scale
            return integrate(val, noise, k, ~k)[0, 1]

        self.assertLess(solve(0.1), 0.01)
        self.assertGreater(solve(3), 2.8)

    def test_half_turn_keeps_the_start_of_each_chord(self):
        height = torch.arange(11 * 9, dtype=torch.float32).view(11, 9) ** 2

        def fields(x):
            return torch.stack([x] + [x.roll(-h, a) - x for a, h in EDGES])

        raw = fields(-height.T.flip((0, 1)))
        vals, _ = undo_view(raw, torch.ones_like(raw), True, True, True)
        expected = fields(height)
        torch.testing.assert_close(vals[0], height)
        for i, (axis, h) in enumerate(EDGES, 1):
            count = height.shape[axis] - h
            torch.testing.assert_close(
                vals[i].narrow(axis, 0, count), expected[i].narrow(axis, 0, count)
            )

    def test_only_observations_affect_prediction(self):
        g = lattice(31, 36)
        k = np.zeros(g.shape[:2], bool)
        s = np.zeros_like(k)
        k[5:23, 2:10] = True
        s[5:23, 10:29] = True
        q = trace(Wave(), self.model, g, k, s, 5)
        g[~k] = np.nan
        extra = trace(Wave(), self.model, g, k, s, 5, extra=True)
        np.testing.assert_array_equal(q[k], g[k])
        np.testing.assert_array_equal(extra[k | s], q[k | s])
        np.testing.assert_array_equal(q[..., 2] > 0, k | s)
        np.testing.assert_array_equal(extra[..., 2] > 0, k | s | collar(k, s))
        self.assertGreater(collar(k, s).sum(), 0)

    def test_no_overhang_through_rim(self):
        k = np.zeros((25, 30), bool)
        k[3:22, 3:27] = True
        s = np.zeros_like(k)
        s[6:19, 7:23] = True
        k[s] = False
        self.assertFalse(collar(k, s).any())

    def test_training_missing_and_edges(self):
        values = torch.arange(37, dtype=torch.float32).expand(1, 40, 40, 37)
        x = jitter(values, torch.full((1, 40, 40), 0.5))
        self.assertEqual(x[0, 20, 20, 0], 4.5)
        self.assertEqual(x[0, 20, 20, -1], 35)
        logits = torch.zeros((1, 10, 40, 40), requires_grad=True)
        h = torch.ones((1, 40, 40))
        w = torch.zeros_like(h)
        w[0, 0, 0] = w[0, -1, 0] = 1
        cost = likelihood(h, w, logits)
        cost.backward()
        self.assertTrue(torch.isfinite(cost))
        self.assertEqual(torch.count_nonzero(logits.grad[:, 1:5]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad[:, 6:]).item(), 0)

    def test_paired_sites(self):
        grid = lattice(310, 380, step=20.5)
        coords = centers(grid, 24)
        self.assertEqual(len(coords), 6)
        for i, (y, x) in enumerate(coords):
            for row, col in coords[:i]:
                self.assertGreater(max(abs(row - y), abs(x - col)), 46)
            self.assertEqual(len(list(layouts(24, i))), 3)
            for _, k, s in layouts(24, i):
                self.assertFalse((k & s).any())
                self.assertEqual(s.sum(), 112 * 112)


if __name__ == "__main__":
    unittest.main()
