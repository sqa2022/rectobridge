import os
import unittest
from pathlib import Path

import numpy as np

from march_focus import correct, focus
from march_local import March, stacks
from march_summary import rows


class Panels(unittest.TestCase):
    def test_both_origins_match_their_baselines(self):
        root = Path(__file__).parent / "results"
        prior = rows(root / "march-strips.csv")
        for label, origin in (("skin", "main"), ("skin-alternate", "alternate")):
            current = rows(root / (label + "-strips.csv"))
            self.assertEqual(len(current), 728)
            for a, b in zip(prior, current, strict=True):
                self.assertEqual((a["scroll"], a["strip"]), (b["scroll"], b["strip"]))
                self.assertEqual(a[origin], b["ridge"])
                self.assertLessEqual(int(b["inner"]), int(b["inner_any"]))
                mixed = max(int(b["inner"]), int(a["earlier"]))
                self.assertEqual(mixed, int(b["mixed"]))
                self.assertEqual(max(int(a[origin]), mixed), int(b["all_sets"]))


class Marks(unittest.TestCase):
    def test_damp_the_mark_and_keep_the_rim(self):
        depth = np.full((41, 41), 80, "f")
        depth[19, 18] = 0
        small = correct(depth, (20, 20), 84, 50)
        self.assertEqual(small[20, 20], 81.5)
        self.assertEqual(small[19, 18], 0)
        self.assertEqual(small[0, 0], 80)
        self.assertEqual(depth[20, 20], 80)
        broad = correct(depth, (20, 20), 73, 50)
        self.assertEqual(broad[20, 20], 75)
        self.assertEqual(broad[19, 18], 0)

    def test_rounded_marks_either_side_of_the_threshold(self):
        depth = np.full((41, 41), 80, "f")
        a = correct(depth, (20, 20), 84.99, 50)
        b = correct(depth, (20, 20), 85.01, 50)
        self.assertLessEqual(np.max(abs(a - b)), 0.25)

    def test_empty_and_split(self):
        a = np.array([[4, 8, 22], [4, 8, 26], [10, 10, 12]])
        self.assertEqual([len(s) for s in stacks(a)], [2, 1])
        self.assertEqual(list(stacks(a[:0])), [])


@unittest.skipUnless(os.environ.get("SKIN_LIB"), "Compile with march_skin.cpp")
class Skin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = March(os.environ["SKIN_LIB"])

    def test_thin_and_broad_launches(self):
        mask = np.zeros((48, 48, 64), "u1")
        mask[:, :, 20:22] = 1
        mask[:, :, 28] = 1
        sites = np.array([[24, 24, 41], [24, 24, 56]])
        g = np.stack([np.full((13, 13), z) for z in (82, 112)]).astype("f")
        g[:, 0, 0] = 0
        for center, target in ((20, 76), (200, 88)):
            q, used = self.lib.skin(mask, sites, g, center)
            np.testing.assert_array_equal(used, [True, False])
            np.testing.assert_array_equal(q[1], g[1])
            np.testing.assert_array_equal(q[0, 1:, :], target)
            np.testing.assert_array_equal(q[:, 0, 0], 0)
        self.assertEqual(g[0, 1, 1], 82)
        sites[0, 0] += 1
        self.assertRaises(ValueError, self.lib.skin, mask, sites, g, 20)

    def test_farther_ridge_is_for_review(self):
        mask = np.zeros((96, 96, 64), "u1")
        mask[:, :, 20] = 1
        self.assertFalse(focus(self.lib, mask, [86, 176, 176]))
        [(s, meta)] = focus(self.lib, mask, [86, 176, 176], anchor=True)
        self.assertEqual(meta["status"], "review")
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["offset_error"], 6)
        self.assertEqual(meta["adjusted_error"], 1)
        self.assertEqual(s.depth.max(), 85)
        self.assertFalse(focus(self.lib, mask, [91, 176, 176], anchor=True))
