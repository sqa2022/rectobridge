"""Run the geometry, sampling and paired comparison checks without a GPU or network."""

import csv
import unittest
from zipfile import ZipFile

import numpy as np
from scipy.optimize import check_grad

from leaf_bind import adjoint, at, calibrate, dense, energy, integrate, shifts
from leaf_blend import blend
from leaf_measure import counts, order, paired, samples
from leaf_rays import transfer
from leaf_scores import correlation, downsample
from leaves import CHARTS, ROOT, Window, fitted, interpolate, render
from radial import Grid


class RayTests(unittest.TestCase):
    def test_flat_wall(self):
        x, z = np.meshgrid(np.arange(-1.0, 2.0), np.arange(3.0, 6.0))
        mesh = np.stack([x, np.full_like(x, 5), z], -1)
        y = np.array([3, 3.5, 4, 4.25, 5])
        t = np.arctan2(np.array([-0.5, 0, 0.75]), 5)
        r, uv = transfer(mesh, y, t, 0, 0)
        np.testing.assert_allclose(r, np.tile(5 / np.cos(t), (5, 1)))
        np.testing.assert_allclose(uv[..., 1], np.tile([0.5, 1, 1.75], (5, 1)))
        np.testing.assert_allclose(uv[..., 0], np.repeat((y - 3)[:, None], 3, 1))
        mesh[1, 1] = -1
        self.assertTrue(np.isnan(transfer(mesh, y, t, 0, 0)[0]).all())

    def test_multiple_intersections(self):
        x, z = np.meshgrid([-2.0, 2.0], [3.0, 6.0])
        wall = np.stack([x, np.full_like(x, 5), z], -1)
        mesh = np.concatenate([wall, -np.ones_like(wall), wall + [0, 1, 0]])
        r, _ = transfer(mesh, np.array([4.0, 5.0]), np.array([-0.01, 0.01]), 0, 0)
        self.assertTrue(np.isnan(r).all())

    def test_normals_and_missing(self):
        x, z = np.meshgrid(np.arange(8.0, 13.0), np.arange(8.0, 13.0))
        mesh = np.stack([x, np.full_like(x, 18), z], -1)
        p, n, ok = interpolate(mesh, np.arange(5), np.arange(5))
        np.testing.assert_allclose(n[..., 1], -1)
        ct = np.broadcast_to(np.arange(36, dtype="u1")[None, :, None], (36, 36, 36))
        slab, v = render(ct, np.zeros(3), p, n, ok)
        self.assertTrue(v.all())
        np.testing.assert_array_equal(slab[:, 2, 2], np.arange(28, 7, -1))
        mesh[2, 2] = -1
        _, _, ok = interpolate(mesh, np.arange(5), np.arange(5))
        self.assertFalse(ok[2, 2])

    def test_coordinates(self):
        grid = Grid(1344, 12, 768)
        a = fitted(np.full((4, 7), 1500), Window(463, 107, 1, 2), grid)
        np.testing.assert_array_equal(a[:, 0, 2], [6900, 6904, 6908, 6912])
        np.testing.assert_allclose(
            np.hypot(a[..., 0] - grid.cx, a[..., 1] - grid.cy), 1500, atol=0.001
        )


class StackTests(unittest.TestCase):
    def test_energy_gradient(self):
        rng = np.random.default_rng(5)
        q = rng.uniform(1410.0, 1420.0, (3, 3, 4))
        v = q.ravel().copy()
        q[1, 1, 1] = 0
        err = check_grad(
            lambda x: energy(x, q)[0], lambda x: energy(x, q)[1], v, epsilon=1e-6
        )
        self.assertLess(err, 0.001)

    def test_missing_never_matches(self):
        data = np.full((2, 4, 4), 1500.0)
        data[0, 1, 1] = 0
        raw = samples(data)
        target = np.full_like(raw, 1500)
        result = counts(raw, target, target)
        self.assertEqual(result["new3"], 25)
        self.assertEqual(result["raw3"], result["rays"] - 25)
        self.assertEqual(result["fit3"], result["rays"])

    def test_slope_interpolation(self):
        rng = np.random.default_rng(11)
        a = rng.uniform(40, 170, (6, 55)).astype("f4")
        profile = np.stack([a, np.roll(a, 2, axis=1)])
        matches = shifts(profile, 0)
        b = at(matches, np.full((2, 1, 6), 1268.5))
        np.testing.assert_allclose(b, 2.0, atol=0.25)

    def test_adjoint(self):
        rng = np.random.default_rng(11)
        a = rng.normal(size=(7, 8, 9))
        for i in range(3):
            d = np.diff(a, axis=i)
            v = rng.normal(size=d.shape)
            self.assertAlmostEqual((v * d).sum(), (adjoint(v, i) * a).sum(), places=4)

    def test_reorder_stack(self):
        q = np.broadcast_to(
            np.array([1260.0, 1272.0, 1284.0])[:, None, None], (3, 8, 8)
        ).copy()
        q[0, 3:5, 3] = 1276.0
        q[2, 5:, 5:] = 0
        a = dense(q)
        shape = (*a.shape[1:], 60)
        field = np.zeros(shape, "f")
        r = integrate(q, calibrate(q), [field[:-1], field[:, :-1]], field, steps=7)
        self.assertGreater(order(samples(q))[0]["crossing"], 0)
        self.assertTrue((np.diff(r, axis=0) > 0).all())
        self.assertLess(abs(r[2, -1, -1] - 1284), 2)

    def test_ink_support(self):
        ok = np.ones((80, 80), bool)
        ok[40, 40] = False
        _, s = downsample(np.zeros_like(ok, dtype="f"), ok)
        self.assertFalse(s[10, 13])
        self.assertTrue(s[10, 15])
        with self.assertRaises(ValueError):
            correlation(s, s, s)

    def test_never_blend_a_different_layer(self):
        a = np.full((5, 5), 1300.0)
        v = np.ones((16, 16), dtype="f4")
        old = {"ink": v, "ok": v > 0}
        new = {"ink": v * 0, "ok": v > 0}
        old["ok"][2, 7] = False
        self.assertFalse(blend(a, a + 4, old, new).any())
        self.assertFalse(blend(a, a * np.nan, old, new).any())
        mixed = blend(a, a, old, new)
        self.assertEqual(mixed[2, 7], 0)
        self.assertEqual(mixed[2, 6], 0.75)


@unittest.skipUnless(
    (ROOT / "leaf-rays.zip").exists(), "Run the data check after exporting the maps"
)
class PublishedTests(unittest.TestCase):
    def test_release_values(self):
        with ZipFile(ROOT / "leaf-rays.zip") as z:
            pages = {}
            for tid in CHARTS:
                with z.open(f"layer-{tid}.npz") as f, np.load(f) as d:
                    pages[tid] = dict(d)
        refs = {i: (d["studio"], None) for i, d in pages.items()}
        with (ROOT / "leaf-scores.csv").open() as f:
            table = {int(r["turn"]): r for r in csv.DictReader(f)}
        with (ROOT / "leaf-geometry.csv").open() as f:
            positions = {int(r["turn"]): r for r in csv.DictReader(f)}
        for tid, d in pages.items():
            v = paired(
                (d["seed_ink"], d["seed_valid"]),
                (d["fit_ink"], d["fit_valid"]),
                refs,
                tid,
            )
            for k, x in v.items():
                self.assertAlmostEqual(float(table[tid][k]), x, places=5)
            self.assertEqual(v["fit_best"], tid)
            for k, x in counts(d["seed"], d["fit"], d["reference"]).items():
                self.assertEqual(int(positions[tid][k]), x)
        for row in order([d["fit"] for d in pages.values()]):
            self.assertEqual(row["crossing"], 0)
