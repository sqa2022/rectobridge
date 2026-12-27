"""Geometry, CT, a small Zarr example, and an independent chain oracle."""

import os
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr

import stitch
from repair import read_mesh, write_mesh
from stitch_ct import Raw, exposure, sample_lines
from stitch_data import cutout, normals, subdivide
from stitch_fetch import source
from stitch_study import reliable


def flat(h=7, w=7):
    y, x = np.mgrid[:h, :w]
    return np.stack([50 + x * 20.5, 50 + y * 20.5, 100 + y * 0], -1).astype("f4")


def exhaustive(cost, w):
    n, k = cost.shape
    marginals = np.full(cost.shape, np.inf)
    rows = np.arange(n)
    for path in product(range(k), repeat=n):
        energy = cost[rows, path].sum() + w * np.square(np.diff(path)).sum()
        marginals[rows, path] = np.minimum(marginals[rows, path], energy)
    return np.minimum(14, marginals - marginals.min())


class MeshTest(unittest.TestCase):
    def test_diagonal(self):
        p = flat(2, 2)
        p[1, 1, 2] = 120
        q = subdivide(p, 4)
        np.testing.assert_array_equal(q[::4, ::4], p)
        self.assertEqual(q[2, 2, 2], 110)
        self.assertEqual(q[3, 1, 2], 105)
        p[0, 0] = -1
        with self.assertRaises(ValueError):
            subdivide(p, 4)

    def test_fold(self):
        p = flat()
        n = normals(p)
        self.assertTrue((stitch.orientation(p, n) > 0).all())
        p[0, 1] = p[1, 0]
        self.assertLess(stitch.orientation(p, n)[0, 0], 0)

    def test_component(self):
        p = flat(30, 30)
        good = np.ones(p.shape[:2], bool)
        good[8:11] = False
        good[:8] = False
        good[0, 0] = True
        good[15, 9] = False
        ((g, area, box),) = list(reliable(p, good))
        self.assertGreater(area, 0.02)
        self.assertEqual(box[0].start, 11)
        np.testing.assert_array_equal(g[4, 9], [-1] * 3)

    def test_subregion_order_and_bounds(self):
        a = np.arange(10**3, dtype=np.uint8).reshape(10, 10, 10)
        lo = np.array([3, 4, 5])
        b = cutout(a, lo, lo + 2, None)
        np.testing.assert_array_equal(b, a[5:7, 4:6, 3:5])
        with self.assertRaises(ValueError):
            cutout(a, lo, lo + 8, None)

    def test_range(self):
        url, span = source("slices/5-6-7-0-128")
        self.assertTrue(url.endswith("/0/5/6/7"))
        self.assertEqual(span, (0, 2097152))

    def test_quadrature(self):
        p, w = sample_lines(np.array([[[0, 0], [2.5, 0]], [[2.5, 0], [2.5, 1]]]))
        self.assertEqual(len(p), 4)
        np.testing.assert_allclose(
            np.average(p, axis=0, weights=w), [5.625 / 3.5, 0.5 / 3.5]
        )

    def test_empty_and_missing_cuts_are_distinguishable(self):
        mesh = flat(2, 2)
        mesh[1, :, 2] = 110
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            np.testing.assert_array_equal(exposure(Raw(root), mesh, 125), np.zeros(5))
            a = exposure(Raw(root), mesh, 105)
            self.assertEqual(a[1], 0)
            self.assertGreater(a[0], 0)
            np.full((128, 128), 65, "u1").tofile(root / "0-0-0-105-106")
            np.testing.assert_allclose(
                exposure(Raw(root), mesh, 105), [20.5, 20.5, 0, 20.5, 20.5]
            )


@unittest.skipUnless(
    os.getenv("STITCH_LIB"), "set STITCH_LIB to the compiled chain solver"
)
class NativeTest(unittest.TestCase):
    def setUp(self):
        self.c = stitch.Chains(os.environ["STITCH_LIB"])

    def test_every_path(self):
        x = np.random.default_rng(4).normal(size=(3, 4, 5))
        for j in (0, 1):
            a = np.moveaxis(x, j, 1)
            ref = np.stack([exhaustive(row, 0.35) for row in a])
            np.testing.assert_allclose(
                np.moveaxis(self.c.sweep(x, j, 0.35), j, 1), ref, atol=2e-6
            )

    def test_bad_arguments(self):
        for axis, w in [(0, 0), (1, -1), (2, 1), (0, np.inf)]:
            with self.assertRaises(ValueError):
                self.c.sweep(np.zeros((1, 1, 2)), axis, w)
        with self.assertRaises(ValueError):
            self.c.sweep(np.zeros((1, 1, 257)), 0, 1)
        with self.assertRaises(ValueError):
            stitch.repair(self.c, None, flat(), (0, 0, 6, 6), 0)

    def test_local_zarr_and_tifxyz(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write_mesh(d / "input", flat(), scale=1 / 20.5)
            a = zarr.open_array(
                str(d / "0"),
                mode="w",
                shape=(220, 210, 210),
                chunks=(32, 128, 128),
                dtype="u1",
            )
            # A descending ridge crosses chunk boundaries and reaches the lower pin.
            z = np.rint(np.interp(np.arange(210), [50, 173], [120, 100])).astype(int)
            for k in range(100, 121):
                rows = np.where(z == k)[0]
                a[k - 1 : k + 2, rows.min() : rows.max() + 1, :] = 255
            argv = [
                "stitch.py",
                os.environ["STITCH_LIB"],
                str(d / "0"),
                str(d / "input"),
                str(d / "out"),
                "--box",
                "0",
                "0",
                "6",
                "6",
            ]
            with patch("sys.argv", argv):
                stitch.main()
            q, meta = read_mesh(d / "out", native=False)
            self.assertEqual(q.shape, (25, 25, 3))
            np.testing.assert_allclose(meta["scale"], [4 / 20.5] * 2)
            np.testing.assert_allclose(q[:, 12, 2], np.linspace(120, 100, 25), atol=2.5)
            self.assertFalse(np.array_equal(q[::4, ::4], flat()))
            np.testing.assert_array_equal(
                read_mesh(d / "input", native=False)[0], flat()
            )
