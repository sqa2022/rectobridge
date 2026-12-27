"""Order, geometry and independent projection checks for variable sheet counts."""

import importlib.util
import unittest

import numpy as np
from scipy.spatial import cKDTree

if importlib.util.find_spec("torch"):
    import torch

    from clearance import close, distance2
    from infill import WEIGHTS, inputs, load, local_fit, predict
    from turn_audit import matches, reference
    from variable import cells, folds, patches, safe_patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
class VariableFit(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((17, 33), bool)
        i, j = np.indices(self.valid.shape)
        self.base = np.stack([j, i, np.full_like(i, 100)], axis=2).astype("f8")
        self.direction = np.zeros_like(self.base)
        self.direction[..., 2] = 1

    def test_same_depth_given_same_count(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        rng = np.random.default_rng(812)
        w = np.repeat([15.0, 35.0, 65.0], 11)[None, :].repeat(17, 0).ravel()
        mask = self.valid
        data = (rng.random((len(w), 76)) > 0.80).astype("u1")
        x = inputs(mask, w, data)
        net = load(WEIGHTS[23])
        v, z, q = local_fit(net, x, w)
        k = v.argmax(1)
        np.testing.assert_array_equal(np.isfinite(z).sum(1), k)
        self.assertTrue((q[~np.isfinite(z)] == 0).all())
        self.assertGreater(len(np.unique(k)), 1)
        for n in (1, 2, 3):
            _, fixed, c = predict(net, x, w, n)
            np.testing.assert_allclose(z[k == n, :n], fixed[k == n], atol=1e-4)
            np.testing.assert_allclose(q[k == n, :n], c[k == n], atol=1e-4)
        back = x.copy()
        back[..., :81] = x[..., 80::-1]
        vote, other, _ = local_fit(net, back, w)
        np.testing.assert_allclose(v, vote, atol=1e-6)
        for n in (1, 2, 3):
            np.testing.assert_allclose(
                z[k == n, :n], w[k == n, None] - other[k == n, :n][:, ::-1], atol=0.001
            )
        with self.assertRaises(ValueError):
            local_fit(net.train(), x, w)

    def test_no_connection_across_count_change(self):
        m = self.valid
        count = 1 + (np.nonzero(m)[1] >= 16).astype(int)
        votes = np.eye(4)[count]
        z = np.tile([9.0, 16.0, np.nan], (len(count), 1))
        z[count == 1, 1] = np.nan
        q = np.isfinite(z).astype(float)
        q[25, 1] = 0.55
        result = list(patches(m, self.base[m], self.direction[m], votes, z, q))
        self.assertEqual([(k, j) for k, j, *_ in result], [(1, 1), (2, 1), (2, 2)])
        one, two, three = [u[3] for u in result]
        self.assertFalse((one & two).any())
        self.assertFalse(two[0, 25])
        np.testing.assert_array_equal(two, three)
        for _, _, mesh, keep in result:
            self.assertTrue((mesh[~keep] == -1).all())
            self.assertGreater(cells(keep).sum(), 64)

    def test_cut_a_jump_and_reject_reversed_triangles(self):
        d = np.full((*self.valid.shape, 1), 7.0)
        d[:, 16:] += 9
        keep = safe_patch(self.valid, self.base, self.direction, d, 64)
        self.assertFalse(keep[:, 15:17].any())
        self.assertTrue(keep[:, :15].all() and keep[:, 17:].all())
        all_cells = cells(self.valid)
        self.assertTrue(folds(self.base, self.base[:, ::-1], all_cells).all())
        self.assertFalse(folds(self.base, self.base, all_cells).any())

    def test_complete_turns_only(self):
        h = np.array(
            [
                [1.0, 12.0, 29.0, 50.0],
                [1.0, np.nan, 29.0, 50.0],
                [1.0, 2.0, 29.0, 50.0],
                [1.0, 19.0, 17.0, 29.0],
                [1.0, 15.0, 31.0, 51.0],
                [30.0, 20.0, 0.0, 45.0],
                [0.0, 29.0, 15.0, 50.0],
            ]
        )
        safe = np.ones_like(h, bool)
        safe[4, 1] = False
        ok, strict, n, _ = reference(h, safe, np.full(len(h), 30.0))
        self.assertEqual(np.flatnonzero(ok).tolist(), [0, 4])
        self.assertEqual(np.flatnonzero(strict).tolist(), [0])
        self.assertEqual(n[0], 1)
        with self.assertRaises(ValueError):
            reference(h, safe, np.full(len(h), 8.0))

    def test_one_to_one(self):
        z = np.array(
            [
                [5.0, 7.0, np.nan],
                [5.0, 7.0, np.nan],
                [2.0, 8.0, 18.0],
                [7.0, 11.0, 21.0],
            ]
        )
        y = np.array(
            [
                [6.0, np.inf, np.inf],
                [4.0, 6.0, np.inf],
                [5.0, 8.0, 15.0],
                [8.0, 18.0, 23.0],
            ]
        )
        self.assertEqual(matches(z, y).tolist(), [1, 2, 1, 2])
        self.assertFalse(matches(z[:, :0], y).any())

    def test_distance_to_face_edge_vertex_and_degenerate_edge(self):
        a = np.zeros((4, 3))
        b = np.tile([8.0, 0, 0], (4, 1))
        c = np.tile([0.0, 8.0, 0], (4, 1))
        c[-1] = b[-1]
        p = np.array(
            [[1.0, 1.0, 2.0], [5.0, 5.0, 0.0], [-1.0, -2.0, 0.0], [2.0, 3.0, 0.0]]
        )
        np.testing.assert_allclose(distance2(p, a, b, c), [4, 2, 5, 9])

    def test_clearance_uses_face_interior_and_skips_self(self):
        grid = self.base[:2, :2] * [24.0, 24.0, 1.0]
        tree = cKDTree([[12.0, 12.0, 103.0], [12.0, 12.0, 101.0], [2.0, 5.0, 100.0]])
        best = np.full(3, np.inf)
        close(tree, grid, best, 8, np.array([0, 1, 2]), 1)
        np.testing.assert_allclose(best, [9.0, np.inf, 0.0])
