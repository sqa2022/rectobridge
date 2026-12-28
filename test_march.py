import os
import unittest

import numpy as np

from march_focus import SIDE, align, focus, rank
from march_local import (
    March,
    configuration,
    crop,
    crossing_sites,
    launches,
    nearby,
    sample_at,
    supported,
)
from march_score import distances, evaluate
from ray_check import Rays
from slab import Sheet


def planes():
    mask = np.zeros((96, 96, 64), "u1")
    mask[:, :, 20] = 255
    mask[:, :, 26] = 255
    return mask


class Placement(unittest.TestCase):
    def test_align_without_wrap(self):
        g = np.zeros((SIDE, SIDE), "f")
        g[1, 1] = 20
        g[-2, -2] = 35
        h = align(g, (3, 4))
        self.assertEqual(h[4, 5], 20)
        self.assertEqual(h.sum(), 20)
        h = align(g, (-3, -4))
        self.assertEqual(h[-5, -6], 35)
        self.assertEqual(h.sum(), 35)

    def test_trace_cannot_vote_for_itself(self):
        g = np.full((SIDE, SIDE), 30.0)
        choice = (0, g, [1600, 1000, 900, 50, 60])
        _, single = rank([choice])
        self.assertEqual(single["common"], 0)
        self.assertEqual(single["status"], "review")
        other = (0, g + 12, choice[2])
        best, many = rank([other, choice, choice, choice])
        self.assertEqual(many["agreement"], 2 * g.size)
        self.assertEqual(many["common"], 3 * g.size)
        np.testing.assert_array_equal(best, g)

    def test_complete_face_only(self):
        p = np.array([[[2, 4], [7, 10]], [[0, 4], [7, 10]]], dtype="f")
        np.testing.assert_allclose(sample_at(p, 0.5, 0.25), [5.25, np.nan])
        np.testing.assert_allclose(sample_at(p, 0.25, 0.5), [4.5, np.nan])
        with self.assertRaises(ValueError):
            sample_at(p, 1.0, 1.0)

    def test_bounded_peaks(self):
        v = planes()
        v[:, :, :2] = 255
        v[:, :, 40:46] = 255
        v[:, :, -2:] = 255
        v[:, :, 21] = 255
        sites = launches(v)
        np.testing.assert_array_equal(sites[:2], [[8, 8, 41], [8, 8, 52]])
        self.assertEqual(len(sites), 50)
        with self.assertRaises(ValueError):
            launches(v, 0)

    def test_original_coordinates(self):
        v = planes()
        view, off, start = configuration(v, True)
        self.assertEqual((off, start), (4, 18))
        self.assertTrue(view[:-1, :-1, 19].all())
        self.assertFalse(view[-1].any())
        q = np.pad(np.full((4, 4), 76.0), ((2, 3), (1, 4)))
        c = crop(0, [18, 18, 38], q)
        np.testing.assert_array_equal(c.xyz((4, 4, 4))[0, 0], [80, 52, 60])

    def test_screen(self):
        rows = [
            [100, 90, 70, 9, 8],
            [120, 95, 40, 60, 35],
            [120, 58, 43, 1, 1],
            [140, 128, 50, 7, 3],
        ]
        np.testing.assert_array_equal(
            supported(np.array(rows)), [True, False, False, False]
        )


@unittest.skipUnless(
    os.environ.get("MARCH_LIB"), "Set MARCH_LIB to the compiled tracking library"
)
class Marching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = March(os.environ["MARCH_LIB"])

    def test_distinct_sheets(self):
        v = planes()
        g, stats = self.lib.batch(v, np.array([[48, 48, 40], [48, 48, 52]]), 16)
        self.assertTrue(supported(stats).all())
        np.testing.assert_equal(g[0], 80)
        np.testing.assert_equal(g[1], 104)
        self.assertTrue((stats[:, 0] == 32**2).all())
        self.assertTrue((stats[:, 1] == 32**2 - 4).all())
        self.assertTrue((stats[:, 1] == stats[:, 2]).all())

    def test_probes_do_not_change_surface(self):
        v = planes()
        p = np.array([[48, 48, 40]])
        g, a = self.lib.batch(v, p, 16)
        v[1::2, 1::2, 20] = 0
        v[46:51, 46:51, 20] = 255
        varied, b = self.lib.batch(v, p, 16)
        np.testing.assert_equal(g, varied)
        self.assertTrue(supported(a)[0])
        self.assertFalse(supported(b)[0])

    def test_small_hole_and_open_cut(self):
        v = planes()
        v[52:56, :, 20] = 0
        v[64:84, :, 20] = 0
        g, _ = self.lib.batch(v, np.array([[48, 48, 40]]), 22)
        self.assertEqual(g[0, 25, 22], 80)
        self.assertTrue((g[0, 40:] == 0).all())

    def test_bad_grid(self):
        v = planes()
        with self.assertRaises(ValueError):
            self.lib.batch(v, np.array([[0, 0, 4]]), 20)
        with self.assertRaises(ValueError):
            self.lib.batch(v.swapaxes(0, 1), np.array([[4, 4, 4]]), 20)

    def test_reproduces_triangle_contacts(self):
        rng = np.random.default_rng(209)
        grid = np.round(4 * rng.normal(90, 1.7, size=(5, 13, 13))).astype("f") / 4
        grid[:, 4, 4] = 0
        grid[1, 3, 6] = 181
        pts = rng.uniform([-8, -8, 81], [104, 104, 99], (1445, 3))
        unit = rng.normal(size=pts.shape)
        unit[:, 2] += 3
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        result = distances(self.lib, grid, pts, unit)
        for d, measured in zip(grid, result, strict=True):
            xyz = Sheet(0, 0, 0, d, 0).xyz((64, 0, 0))
            rays = Rays([("x", pts[:, ::-1] + [0, 0, 64], unit[:, ::-1])])
            rays.measure(xyz)
            np.testing.assert_allclose(measured, rays.best, atol=1e-8)

    def test_on_edges(self):
        p = np.array([[0, 0, 6], [4, 4, 8], [8, 8, 16], [9, 9, 11], [2, 7, 9]])
        d = distances(self.lib, np.full((1, 2, 2), 10), p, np.tile([0, 0, 1], (5, 1)))
        np.testing.assert_equal(d[0], [4, 2, 6, np.inf, 1])

    def test_measure(self):
        v = planes()
        a = np.array([[80, 54, 64], [79, 76, 56], [104, 56, 64], [108, 56, 86]])
        refs = [("plane", a, np.tile([1, 0, 0], (4, 1)))]
        rows, stats = evaluate(self.lib, v, refs, radius=14)
        self.assertEqual(rows[0]["single3"], 2)
        self.assertEqual(rows[0]["at3"], 3)
        self.assertEqual(rows[0]["at6"], 4)
        self.assertEqual(len(stats), 2)

    def test_near_query(self):
        p = np.array([80, 176, 176])
        results = list(nearby(self.lib, planes(), p, radius=16))
        self.assertEqual(len(results), 1)
        chart, info = results[0]
        self.assertEqual(info["status"], "supported")
        self.assertEqual(info["agreement"], info["common"])
        self.assertTrue((chart.depth == 80).all())
        with self.assertRaises(ValueError):
            list(nearby(self.lib, planes(), -p))

    def test_batch_keeps_input_order_and_layers(self):
        xyz = [[104, 176, 176], [92, 176, 176], [80, 176, 176], [104, 176, 176]]
        above, gap, below, again = crossing_sites(self.lib, planes(), xyz, radius=16)
        self.assertEqual(gap, [])
        self.assertTrue((above[0][0].depth == 104).all())
        self.assertTrue((below[0][0].depth == 80).all())
        np.testing.assert_array_equal(above[0][0].depth, again[0][0].depth)

    def test_invalid_batch(self):
        for bad in ([256, 1, 1], [1, np.nan, 1], [-1, 1, 1], [0, 0]):
            with self.assertRaises(ValueError):
                crossing_sites(self.lib, planes(), [bad])

    def test_focus_keeps_layers_separate(self):
        for x in (80, 104):
            [(chart, info)] = focus(self.lib, planes(), [x, 176, 176])
            self.assertEqual(info["starts"], 25)
            self.assertEqual(info["status"], "supported")
            self.assertTrue((chart.depth == x).all())
        self.assertFalse(focus(self.lib, planes(), [92, 176, 176]))

    def test_focus_origin_and_boundary(self):
        v = np.zeros((240, 240, 240), dtype="u1")
        v[:, 130, :] = 255
        [(chart, info)] = focus(self.lib, v, [532, 520, 574])
        self.assertEqual(info["axis"], 1)
        xyz = chart.xyz()
        self.assertTrue((xyz[..., 1] == 520).all())
        np.testing.assert_array_equal(xyz[SIDE // 2, SIDE // 2], [528, 520, 576])
        [(chart, _)] = focus(self.lib, planes(), [80, 8, 8])
        self.assertEqual((chart.row, chart.column), (0, 0))
        self.assertTrue((chart.depth == 80).all())

    def test_focus_rejects_invalid_locations(self):
        for p in ([4, 3], [4, 2, -1], [256, 4, 8], [1, 2, np.inf]):
            with self.assertRaises(ValueError):
                focus(self.lib, planes(), p)
        self.assertFalse(focus(self.lib, np.zeros_like(planes()), [80, 176, 176]))
