"""Geometry, masking and sampling checks for the PHerc0139 local tracer."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from front import angles
from test_winding import Wave, lattice

if importlib.util.find_spec("torch"):
    import torch

    from recenter import load, reconstruct, straighten
    from recenter_demo import CASES, INPUTS, replay
    from train_recenter import problem, target, windows


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "install PyTorch for local refinement"
)
class Refinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.net = load()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_planar_edges(self):
        g = lattice()
        g[..., 2] = 90
        k = np.zeros(g.shape[:2], bool)
        k[:3] = True
        np.testing.assert_array_equal(g, straighten(g, k, ~k, 5))

    def test_jump_between_two_undamaged_halves(self):
        g = lattice()
        g[..., 2] = 90
        k = np.zeros(g.shape[:2], bool)
        k[:, :4] = True
        g[:, 9:, 2] += 13
        out = straighten(g, k, ~k, 5)
        np.testing.assert_array_equal(out[k], g[k])
        self.assertLess(np.max(np.abs(out[..., 2] - 90)), 1.0)

    def test_hidden_coordinates_are_irrelevant(self):
        g = lattice(25, 27)
        k = np.zeros(g.shape[:2], bool)
        k[3:-3, :5] = True
        s = np.zeros_like(k)
        s[3:-3, 5:] = True
        q = reconstruct(Wave(), g, k, s, 5, self.net)
        g[~k] = np.nan
        again = reconstruct(Wave(), g, k, s, 5, self.net)
        np.testing.assert_array_equal(q, again)
        np.testing.assert_array_equal(q[k], g[k])
        self.assertTrue((q[~(k | s)] == -1).all())
        self.assertTrue(np.isfinite(q).all())

    def test_reject_coarse_source(self):
        g = lattice()
        k = np.zeros(g.shape[:2], bool)
        k[:, :5] = True
        with self.assertRaisesRegex(ValueError, "fine"):
            reconstruct(Wave(), g, k, ~k, 20.5, self.net)

    def test_signed_training_distance(self):
        g = lattice()
        g[..., 2] = 90
        area = np.ones(g.shape[:2], bool)
        normals = angles(g, area).reshape(g.shape)
        draft = g + 2 * normals
        np.testing.assert_allclose(target(draft, g, normals, area), -2)
        self.assertTrue(np.isnan(target(draft, g, -normals, area)).all())

    def test_transfer_requests(self):
        a, b, c = list(windows(lattice(64, 64, step=20.5), 9123, count=3))
        for j, grid in enumerate((a, b, c)):
            k, s = problem(j + 2)
            self.assertEqual(grid.shape, (160, 160, 3))
            self.assertEqual(s.sum(), 112**2)
            self.assertFalse((k & s).any())
            self.assertEqual(k.sum(), (24 * 112, 48 * 112, 160**2 - 112**2)[j])
            self.assertTrue(np.isfinite(grid).all())

    def test_offline_extensions(self):
        archive = Path(__file__).parent / "results" / "extension.zip"
        with TemporaryDirectory() as tmp, ZipFile(archive) as files:
            root = Path(tmp)
            inputs = {f"{case}/{entry}" for case in CASES for entry in INPUTS}
            self.assertEqual(
                inputs,
                {p for p in files.namelist() if p.startswith(("short/", "long/"))},
            )
            files.extractall(root)
            with patch("ripple.get", side_effect=AssertionError("unexpected download")):
                replay(root, root / "fits")
            for case in CASES:
                self.assertTrue(
                    (root / "fits" / f"{case}.tifxyz" / "meta.json").is_file()
                )
