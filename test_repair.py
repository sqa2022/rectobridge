"""Offline tests. The example is an MIT-licensed coordinate grid with no CT samples."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from bridge import banks, bounds, frame, sample
from geometry import predict
from holes import COSTS, proposals
from refine import solve
from repair import WEIGHTS, read_mesh, repair, write_mesh


def plane(h=48, w=112):
    y, x = np.indices((h, w), dtype=np.float32)
    return np.stack([50 + 2 * x, 51 + 2 * y, 30 + 0 * x], -1)


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("example.npz")) as example:
            cls.xyz = example["xyz"]
        with np.load(WEIGHTS) as params:
            cls.kernel = params["64"]

    def test_no_hidden_coordinates_used(self):
        a = self.xyz.copy()
        b = self.xyz.copy()
        a[:, 24:88] = np.nan
        b[:, 24:88] = np.random.default_rng(1).normal(size=b[:, 24:88].shape)
        for f in (lambda g: predict(*banks(g), self.kernel), lambda g: frame(*banks(g), 64)[1]):
            np.testing.assert_array_equal(f(a), f(b))

    def test_reflection_and_translation(self):
        g = self.xyz
        proposal = predict(*banks(g), self.kernel)
        mirrored = predict(*banks(g[:, ::-1]), self.kernel)
        np.testing.assert_allclose(proposal, mirrored[:, ::-1], atol=0.002)
        shifted = predict(*banks(g + 10), self.kernel)
        np.testing.assert_allclose(proposal + 10, shifted, atol=0.002)

    def test_three_widths(self):
        for w in (32, 64, 96):
            g = plane()
            k = (112 - w) // 2
            g[:, k : k + w] = -1
            out = repair(g, (k, 0, w, 48), "x", WEIGHTS)
            np.testing.assert_allclose(out, plane(), atol=1e-4)

    def test_vertical_missing_band(self):
        g = plane()
        g[:, 24:88] = -1
        out = repair(g.transpose(1, 0, 2), (0, 24, 48, 64), "y", WEIGHTS)
        np.testing.assert_allclose(out, plane().transpose(1, 0, 2), atol=1e-4)

    def test_preserve_every_known_node(self):
        g = self.xyz.copy()
        g[:, 24:88] = -1
        out = repair(g, (24, 0, 64, 48), "x", WEIGHTS)
        np.testing.assert_array_equal(out[g[..., 0] >= 0], g[g[..., 0] >= 0])
        self.assertLess(np.linalg.norm(out[:, 24:88] - self.xyz[:, 24:88], axis=-1).mean(), 2)
        self.assertEqual(g[2, 30, 0], -1)

    def test_replacement_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError, "intact"):
            repair(plane(), (24, 0, 64, 48), "x", WEIGHTS)

    def test_broken_anchor(self):
        grid = plane()
        grid[:, 23] = -1
        with self.assertRaisesRegex(ValueError, "anchor"):
            banks(grid)

    def test_nonzero_origin_xyz_zyx(self):
        _, centre, n = frame(*banks(plane()), 64)
        lo, hi = bounds(centre, n)
        z, y, x = np.indices((hi - lo)[::-1])
        a = (x + 2 * y + 3 * z).astype(np.float32)
        img = sample(a, lo, centre, n)
        expected = (centre - lo) @ [1, 2, 3]
        np.testing.assert_allclose(img[:, :, 24], expected, atol=1e-4)
        np.testing.assert_allclose(img[:, :, 27], expected + 9, atol=1e-4)
        with self.assertRaisesRegex(ValueError, "cover"):
            sample(a, lo + 1, centre, n)

    def test_flat_ct(self):
        g = plane()
        image = np.ones((48, 80, 48), np.float32)
        actual = solve(g, self.kernel, image)
        np.testing.assert_allclose(actual, g[:, 24:-24], atol=0.02)

    def test_ct_tracking(self):
        g = plane()
        cols = np.arange(80)
        off = 4 * np.sin(np.pi * np.clip((cols - 7) / 65, 0, 1)) ** 2
        ct = np.broadcast_to(
            180 * np.exp(-0.5 * ((np.arange(-24, 24) - off[:, None]) / 2) ** 2), (48, 80, 48)
        )
        out = solve(g, self.kernel, ct)
        self.assertLess(np.mean(abs(out[..., 2] - 30 - off[None, 8:-8])), 0.9)

    def test_tifxyz_and_mask_scaling(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "example"
            g = plane()
            write_mesh(base, g)
            mask = np.full((96, 224), 255, dtype=np.uint8)
            mask[3, 5] = 0
            tifffile.imwrite(base / "mask.tif", mask)
            out, meta = read_mesh(base)
            np.testing.assert_array_equal(out[1, 2], [-1] * 3)
            self.assertEqual((out[..., 0] < 0).sum(), 1)
            self.assertEqual(meta["bbox"], [[50, 51, 30], [272, 145, 30]])
            with self.assertRaises(FileExistsError):
                write_mesh(base, g)
            meta["scale"] = [0.05, 0.05]
            (base / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                read_mesh(base)


class TestHoles(unittest.TestCase):
    def test_separate_holes_and_exterior(self):
        g = plane()
        g[0:10, :10] = -1
        g[14:25, 15:26] = -1
        g[32:39, 71:90] = -1
        g[35:38, 70] = -1
        result, info = proposals(g, np.load(COSTS))
        self.assertEqual(info["proposed"], 2)
        self.assertEqual(info["added"], 257)
        target = plane()
        target[0:10, :10] = -1
        np.testing.assert_allclose(result, target, atol=1e-4)
        np.testing.assert_array_equal(result[g[..., 2] > 0], g[g[..., 2] > 0])

    def test_skip_large_or_distorted(self):
        g = plane()
        g[15:35, 25:55] = -1
        g[6, 7] = -1
        g[6, 8, 2] += 30
        result, report = proposals(g, np.load(COSTS), max_nodes=100)
        np.testing.assert_array_equal(result, g)
        self.assertEqual(report["proposed"], 0)

    def test_intact(self):
        g = plane()
        out, stats = proposals(g, np.load(COSTS))
        self.assertEqual(stats["holes"], 0)
        np.testing.assert_array_equal(g, out)


if __name__ == "__main__":
    unittest.main()
