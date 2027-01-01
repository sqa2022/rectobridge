"""Offline regression checks for the polar tracer and compact surface archive."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from radial import (
    Grid,
    Kernels,
    Patch,
    area_cm2,
    connected,
    crop,
    export,
    regularize,
    save,
    sheets,
)


class RadialTests(unittest.TestCase):
    def test_partial_slabs_and_chunk_seams(self):
        lo = np.array((92, 93, 88))
        hi = np.array((99, 101, 105))

        def block(key):
            return np.full((96,) * 3, 1 + key[0] * 16 + key[1] * 4 + key[2], np.uint8)

        stack = np.concatenate([crop(block, lo, hi, j) for j in (0, 1)])
        self.assertFalse(stack[:92].any())
        self.assertFalse(stack[99:].any())
        self.assertEqual(stack[92, 2, 7], 1)
        self.assertEqual(stack[98, 7, 16], 22)
        self.assertEqual(stack[95, 2, 8], 2)

    def test_no_spurious_bridge(self):
        r = np.full((12, 21), 50, "f4")
        r[:, 11:] = 91
        r[4, 3] = np.nan
        out = regularize(r)
        self.assertAlmostEqual(out[4, 3], 50)
        self.assertTrue(np.isnan(out[:, 10:12]).all())
        self.assertEqual(len(list(connected(out))), 2)

    def test_only_edge_contact_joins_two_regions(self):
        r = np.full((12, 12), np.nan, "f4")
        r[:6, :6] = 8
        r[5:, 5:] = 8
        self.assertEqual([x[2].shape for x in connected(r)], [(6, 6), (7, 7)])

    def test_area_on_a_plane(self):
        y, x = np.indices((6, 8))
        xyz = np.stack([x * 10, y * 5, np.ones_like(x)], axis=2)
        self.assertAlmostEqual(area_cm2(xyz, 10), 35 * 50 * 1e-6)
        xyz[1, 1] = -1
        self.assertAlmostEqual(area_cm2(xyz, 10), 31 * 50 * 1e-6)

    def test_declared_extent_for_long_spirals(self):
        grid = Grid(100, angles=32)
        p = Patch(0, 142 * grid.angles, np.full((3, 3), 800, "<u2"))
        with tempfile.TemporaryDirectory() as td:
            for turns in (143, 142, 385, 143.5):
                out = Path(td) / f"{turns}.zip"
                save(out, grid, [(p, 0.0)], {"turns": turns}, multi_turn=True)
                if turns == 143:
                    self.assertEqual(
                        next(sheets(out, allow_strips=True))[2].column, p.column
                    )
                else:
                    with self.assertRaises(ValueError):
                        next(sheets(out, allow_strips=True))

    def test_archive_round_trip(self):
        r = np.array([[801, 804, 804], [806, 0, 791], [792, 811, 780]], "<u2")
        grid = Grid(700)
        p = Patch(4, 78, r)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "example.zip"
            save(out, grid, [(p, 0.0)], {})
            ((g, item, copy),) = sheets(out)
            self.assertEqual(g, grid)
            np.testing.assert_array_equal(copy.radius, r)
            self.assertEqual(item["vertices"], 8)
            dest = Path(td) / "meshes"
            export(out, dest)
            with self.assertRaises(FileExistsError):
                export(out, dest)
            xyz = np.stack(
                [
                    tifffile.imread(dest / "sheet-0000.tifxyz" / f"{c}.tif")
                    for c in "xyz"
                ],
                axis=2,
            )
            np.testing.assert_array_equal(p.xyz(grid), xyz)
            np.testing.assert_array_equal(xyz[1, 1], -1)


@unittest.skipUnless(
    os.environ.get("RADIAL_LIB"), "set RADIAL_LIB to the compiled library"
)
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ops = Kernels(os.environ["RADIAL_LIB"])

    def test_reslice_against_scipy_on_non_square_planes(self):
        vol = np.random.default_rng(22).choice(np.array([0, 255], "u1"), (6, 41, 53))
        xy = (23.318, 21.86)
        packed = self.ops.sample(vol[::2], xy, 47, 72, 2)
        theta = np.arange(47)[:, None] * (2 * np.pi / 47)
        x, y = [
            a + v * np.arange(72) / 2
            for a, v in zip(xy, (np.sin(theta), np.cos(theta)))
        ]
        want = [
            map_coordinates(b.astype("f8"), [y, x], order=1) >= 127.5 for b in vol[::2]
        ]
        np.testing.assert_array_equal(np.unpackbits(packed, axis=2), want)

    def test_two_shells_and_blank_volume(self):
        grid = Grid(100, angles=32)
        data = np.zeros((48, 64, 104), "u1")
        self.assertFalse(self.ops.trace(np.packbits(data, axis=-1), grid))
        data[:, :, 11:15] = 1
        data[:, :, 55:60] = 1
        curves = self.ops.trace(np.packbits(data, axis=-1), grid)
        self.assertEqual(len(curves), 2)
        for group, twice in zip(sorted(curves, key=lambda a: a[0, 1]), [25, 114]):
            np.testing.assert_array_equal(np.sort(group[:, 0]), np.arange(24 * 32))
            np.testing.assert_array_equal(group[:, 1], twice)

    def test_missing_midpoints_stop_a_join(self):
        grid = Grid(100, angles=32)
        data = np.zeros((64, 64, 96), "u1")
        data[:, :, 32:36] = 1
        data[31] = 0
        groups = self.ops.trace(np.packbits(data, axis=-1), grid)
        self.assertEqual(sorted(map(len, groups)), [512, 512])

    def test_large_field_keeps_outer_shell(self):
        rays = self.ops.sample(np.zeros((48, 12, 13), "u1"), (6, 5), 64, 9216, 4)
        self.assertFalse(rays.any())
        rays[:, :, 1100] = 0b00111100
        (group,) = self.ops.trace(rays, Grid(0, angles=32))
        np.testing.assert_array_equal(group[:, 1], 2 * 8800 + 7)
        from radial import patches

        with self.assertRaisesRegex(ValueError, "16-bit"):
            list(patches([group], Grid(0, angles=32)))

    def test_invalid_dimensions_do_not_reach_kernel(self):
        with self.assertRaises(ValueError):
            self.ops.trace(np.zeros((100, 32, 8), "u1"), Grid(100))
        with self.assertRaises(ValueError):
            self.ops.sample(np.zeros((2, 11, 19), "u1"), (2, 4), 32, 15, 2)


@unittest.skipUnless(
    os.environ.get("RADIAL_DISTANCE"), "set RADIAL_DISTANCE to the distance library"
)
class DistanceTests(unittest.TestCase):
    def test_nearest_against_exhaustive_faces(self):
        from clearance import distance2
        from radial_audit import Distances

        rng = np.random.default_rng(18)
        p = (rng.random((600, 3)) * [130, 110, 55] - [30, 25, 0]).astype("f4")
        mesh = (rng.random((6, 9, 3)) * [100, 90, 30] - [20, 15, -1]).astype("f4")
        mesh[0, 0] = mesh[0, 1]
        mesh[3, 5] = -1
        best = np.full(len(p), np.inf)
        for row in range(5):
            for col in range(8):
                a, b, c, d = mesh[row : row + 2, col : col + 2].reshape(4, 3)
                if min(a[2], b[2], c[2], d[2]) <= 0:
                    continue
                for j in (b, c):
                    tri = [np.broadcast_to(x, p.shape).astype("f8") for x in (a, j, d)]
                    best = np.minimum(best, distance2(p.astype("f8"), *tri))
        best[best > 64] = np.inf
        with Distances(os.environ["RADIAL_DISTANCE"], p) as idx:
            idx.update(mesh, 8)
            np.testing.assert_allclose(idx.d2, best, rtol=1e-9, atol=1e-9)
            np.testing.assert_array_equal(
                idx.nearest, np.where(np.isfinite(best), 8, -1)
            )

    def test_own_patch_excluded_and_boundary_included(self):
        from radial_audit import Distances

        pts = np.array([[0, 0, 1], [0, 0, 9], [0, 0, 9.1]])
        face = np.array([[[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]]])
        with Distances(os.environ["RADIAL_DISTANCE"], pts, [1, 2, 3]) as idx:
            idx.update(face, 1)
            np.testing.assert_array_equal(idx.d2, [np.inf, 64, np.inf])
            idx.reset()
            idx.update(face, 2)
            np.testing.assert_array_equal(idx.d2, [0, np.inf, np.inf])
