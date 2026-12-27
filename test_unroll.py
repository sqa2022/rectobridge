"""Offline tests for registration, masks and tile boundaries."""

import unittest

import numpy as np

from test_repair import plane
from unroll import pixels, sample_layers


class TestLayers(unittest.TestCase):
    def setUp(self):
        z, y, x = np.indices((50, 96, 90), dtype=np.uint8)
        self.ct = x + y + z
        self.mesh = plane(11, 9)

    def region(self, lo, hi):
        x, y, z = lo
        u, v, w = hi
        return self.ct[z:w, y:v, x:u]

    def test_origin_axes_and_plane_spacing(self):
        sample, mask = sample_layers(self.mesh, [-2, 0, 2], self.region, tile=4)
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(sample, self.ct[[28, 30, 32], 51:72, 50:67])

    def test_masked_hole_and_no_interpolation_across_it(self):
        self.mesh[5, 4] = -1
        _, _, ok = pixels(self.mesh)
        layer, mask = sample_layers(self.mesh, [0], self.region, tile=2)
        np.testing.assert_array_equal(ok, mask)
        self.assertEqual(int((~mask).sum()), 9)
        self.assertFalse(layer[0, 9:12, 7:10].any())
        np.testing.assert_array_equal(layer[0, mask], self.ct[30, 51:72, 50:67][mask])

    def test_curve_and_mask_cross_tile_seams(self):
        self.mesh[..., 2] += 2 * np.sin(np.arange(9) / 3)
        self.mesh[4:7, 5] = -1
        for small, large in zip(
            sample_layers(self.mesh, [-1, 0, 1], self.region, tile=3),
            sample_layers(self.mesh, [-1, 0, 1], self.region),
            strict=True,
        ):
            np.testing.assert_array_equal(small, large)

    def test_outside_volume(self):
        self.mesh[..., 2] += 19
        with self.assertRaisesRegex(ValueError, "cover"):
            sample_layers(self.mesh, [-2, 2], self.region)

    def test_missing_mesh_requires_no_read(self):
        sample, valid = sample_layers(self.mesh * 0 - 1, [0], None)
        self.assertFalse(valid.any())
        self.assertFalse(sample.any())
