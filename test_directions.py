import csv
import unittest
from unittest.mock import patch

import numpy as np

from directions import neighbours, sample, score, select
from rim_fill import bins, extend
from slab import Sheet
from survey import ROOT


class Directions(unittest.TestCase):
    def test_shifted_samples_never_share_a_block(self):
        a, b = sample(), sample(True)
        self.assertFalse((a & b).any())
        for s in (a, b):
            self.assertFalse(s[:42].any())
            self.assertEqual(s.sum(), 1200)
            self.assertTrue((s[42:].reshape(12, 10, 8, 10, 8).sum((2, 4)) == 1).all())

    def test_border_missing_neighbour_and_height_limit(self):
        y, x = np.indices((7, 7))
        g = np.stack([x + 40, y + 40, x * 0 + 5376], axis=2)
        g[2, 2] = -1
        self.assertEqual(len(neighbours(g)[0]), 20)
        g[4, 4, 2] = 5375
        groups = select([g], np.ones_like(sample()))
        self.assertEqual(len(groups[42, 0, 0]), 19)

    def test_axis_order_orientation_flip_and_mask(self):
        v = np.array(
            [
                [1, 2, 3, 0, 0, -4],
                [0, 2, 3, 0, 0, 12],
                [0, 2, 3, 1, 0, 0],
                [3, 2, 1, 0, 0, 20],
            ]
        )
        nx = np.zeros((4, 4, 4), "u1")
        nx[:2, 2, 3] = 128
        self.assertEqual(score(v, nx, nx), [4, 9.25, 4.25, 4])

    def test_priority_prevents_two_charts_filling_the_same_site(self):
        v = np.zeros((24, 24, 24), "u1")
        a = Sheet(0, 0, 0, np.full((9, 5), 32, "f"), 1)
        b = Sheet(0, 0, 6, np.full((9, 5), 32, "f"), 0.75)

        def proposed(s, v, n):
            h = np.full((9, 6), 32, "f")
            return Sheet(0, 0, 0 if s is a else 5, h, s.area)

        with patch("rim_fill.grow", side_effect=proposed):
            c, d = list(extend([b, a], v, 8, 1))
        self.assertEqual(c.depth.shape, (9, 6))
        self.assertEqual(d.column, 6)
        self.assertEqual(d.depth.shape, (9, 5))
        self.assertEqual(tuple(q.max() for q in bins(d, (12, 12, 12))[2]), (8, 10, 4))


def csv_rows(name):
    with (ROOT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


class Results(unittest.TestCase):
    def test_click_does_not_exceed_the_best_single_chart(self):
        selected = csv_rows("tower-click")
        self.assertEqual(len(selected), 815)
        for f, key in (("winding", "winding"), ("full", "combined")):
            records = csv_rows("tower-" + f)
            for r, s in zip(records, selected, strict=True):
                self.assertEqual(s["strip"], r["strip"])
                self.assertLessEqual(int(s[key]), int(r["single3"]))
                self.assertLessEqual(int(r["single3"]), int(r["at3"]))
                self.assertLessEqual(int(r["at3"]), int(r["at6"]))

    def test_area_is_counted_only_where_normals_exist(self):
        used = set()
        for shift, label in enumerate(("directions", "directions-shift")):
            frame = sample(bool(shift))
            for r in csv_rows(label):
                key = tuple(int(r[k]) for k in "zyx")
                self.assertNotIn(key, used)
                used.add(key)
                self.assertTrue(frame[key])
                for name in ("peer", "radial", "tiles", "extended"):
                    a, b, c = [
                        float(r[name + "_" + k]) for k in ("area", "valid", "along")
                    ]
                    self.assertTrue(0 <= c <= b <= a)
