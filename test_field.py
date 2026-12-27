"""Regression tests for XY alignment and sparse CT reads across chunk boundaries."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from field import centres, sample_scan
from prepare import SIDE
from review import contrast
from test_repair import plane
from texture import render, scores


class VolumeDouble:
    end = np.array([256, 256, 256])

    def __init__(self):
        self.requested = set()

    def read(self, addr):
        self.requested.add(addr)
        x, y, z = np.array(addr) * SIDE
        return self.crop([x, y, z], [x + SIDE, y + SIDE, z + SIDE], None)

    def crop(self, lo, hi, pool):
        x, y, z = lo
        u, v, w = hi
        i, j, k = np.ogrid[z:w, y:v, x:u]
        return ((7 * i + 5 * j + 3 * k) % 255).astype(np.uint8)


class TestScan(unittest.TestCase):
    def test_centres_in_nonconvex_component(self):
        pts = np.array(
            [[1, 2, 4], [1, 3, 4], [1, 4, 4], [2, 4, 4], [3, 4, 4], [5, 5, 1]]
        )
        # The centroid falls in the empty corner. The first closest member wins.
        self.assertEqual(centres(pts), [(4, 1, 3, 5), (1, 5, 5, 1)])

    def test_sparse_scan_roundtrip(self):
        vol = VolumeDouble()
        grid = plane(8, 8) + [72, 71, 98]
        grid = grid.astype(np.float32)
        with ThreadPoolExecutor(2) as pool:
            layers, xy, origins, valid = sample_scan(grid, [(2, 3, 3, 1)], vol, pool)
        self.assertEqual(len(vol.requested), 8)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(origins, [[128, 128, 128]])
        ref = vol.crop([122, 122, 124], [137, 137, 133], None)
        np.testing.assert_array_equal(layers, contrast(ref[::4]))
        np.testing.assert_array_equal(
            xy, contrast(vol.crop([80, 80, 128], [176, 176, 129], None)[0])
        )

    def test_reserved_cut_rejected_before_reads(self):
        v = VolumeDouble()
        v.end = np.array([256, 256, 128])
        grid = plane(8, 8) + [72, 71, 98]
        with self.assertRaisesRegex(ValueError, "eligible"):
            sample_scan(grid, [(2, 3, 3, 1)], v, None)
        self.assertFalse(v.requested)

    def test_fractional_texture(self):
        xyz = plane(5, 6) + [0.25, 0.5, 0.75]
        img = render(VolumeDouble(), {"mesh": xyz}, None)["mesh"]
        self.assertAlmostEqual(
            img[0, 0], (7 * 30 + 5 * 51 + 3 * 50) % 255 + 8.5, places=5
        )
        err, r = scores(img + 10, img)
        self.assertAlmostEqual(err, 10)
        self.assertAlmostEqual(r, 1)
