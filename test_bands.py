import csv
import unittest
from unittest.mock import patch

import numpy as np

from band_join import chain, proposed
from band_probe import crossings, interpolate
from band_score import compare, totals
from bands import BANDS, center, sectors
from radial import Grid, Patch
from ray_check import Rays
from roll import paths
from survey import ROOT


class Bands(unittest.TestCase):
    def test_projection_uses_absolute_positions_and_ignores_thickness(self):
        a = np.zeros((48, 4, 4), "u1")
        a[::16, 1, 2] = 255
        a[0, 3, 0] = 255
        with patch("bands.decode", return_value=a):
            self.assertEqual(center([[("f", 0, 1)], [("g", 2, 1)]]), (772, 776))
            self.assertRaises(ValueError, center, [[], []])

    def test_sector_indices_keep_full_angle(self):
        class Kernel:
            def trace(self, raw, g, **options):
                self.width = raw.shape[1]
                return [np.array([[0, 0], [7, 1], [8, 2], [15, 3]])]

        k = Kernel()
        with patch("bands.patches", side_effect=lambda gs, g, a: gs):
            a, b = list(sectors(k, np.zeros((4, 32, 2), "u1"), Grid(0, angles=16)))
        self.assertEqual(k.width, 16)
        np.testing.assert_array_equal(a[:, 0], [0, 7, 16, 23])
        np.testing.assert_array_equal(b[:, 0], [8, 15, 24, 31])

    def test_cross_half_then_wrap(self):
        grid = Grid(200, angles=64)

        def section(x, width, r):
            return grid, {"cm2": 0}, Patch(0, x, np.full((28, width), 8 * r, "u2"))

        sheets = [
            section(18, 14, 101),
            section(32, 32, 103),
            section(0, 15, 105),
            section(0, 12, 140),
        ]
        routes = list(paths(proposed(sheets)))
        self.assertEqual(routes, [[0, 1, 2]])
        [(p, _, ids), (_, _, alone)] = list(chain(sheets, routes))
        self.assertEqual(alone, [3])
        self.assertEqual(p.column, 18)
        self.assertEqual(ids, [0, 1, 2])
        np.testing.assert_array_equal(
            p.radius, np.hstack([sheets[i][2].radius for i in ids])
        )
        hits = list(crossings(grid, p))
        self.assertEqual([cut for cut, xyz in hits], [32, 64])
        self.assertEqual(hits[0][1].shape, (28, 3, 3))
        self.assertRaises(ValueError, list, chain(sheets, [[0, 2]]))

    def test_interpolate_across_a_brick_boundary(self):
        brick = np.broadcast_to(np.arange(192, dtype="u1"), (3, 4, 192))
        q = np.array([[[766, 8, 4], [768, 8, 4], [769, 8, 4]]])
        with patch("band_probe.decode", return_value=brick):
            a = interpolate({(0, 0, 0): 1, (0, 0, 1): 2}, q)
            np.testing.assert_allclose(a, [[95.5, 0, 0.25]])
            self.assertRaises(ValueError, interpolate, {}, q + 0.1)

    def test_normal_tolerance_and_intersection(self):
        ref = [
            (
                "r",
                np.array([[1, 1, 10], [1, 1, 15]]),
                np.array([[0.0, 0, 1], [0.0, 0, 1]]),
            )
        ]
        m = Rays(ref)
        n = Rays(ref, cosine=np.cos(np.deg2rad(15)))
        y, x = np.mgrid[:3, :3]
        xyz = np.stack([x, y, 10 + 0.4 * x], -1)
        for obj in (m, n):
            obj.measure(xyz)
        [row] = compare(m, n, "tilt")
        self.assertEqual((row["peer3"], row["peer6"], row["common6"]), (1, 2, 0))
        self.assertRaises(ValueError, Rays, ref, cosine=1.2)

    def test_public_tables_are_paired(self):
        def load(label):
            with (ROOT / (label + ".csv")).open() as f:
                return [
                    {k: v if k == "band" else int(v) for k, v in row.items()}
                    for row in csv.DictReader(f)
                ]

        for summary, detail in (
            ("band-score", "band-strips"),
            ("band-strict", "band-strict-strips"),
        ):
            rows = load(detail)
            self.assertEqual(len(rows), 786)
            self.assertEqual(
                load(summary),
                [totals([r for r in rows if r["band"] == s]) for s in BANDS],
            )
            for row in rows:
                for method in ["radial", "peer"]:
                    self.assertLessEqual(row[method + "_one"], row[method + "3"])
                    self.assertLessEqual(row[method + "3"], row[method + "6"])
                    self.assertLessEqual(row[method + "_common3"], row["common6"])
                self.assertLessEqual(row["closer"] + row["farther"], row["common6"])
