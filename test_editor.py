"""Coordinate and masking checks for the offline CT editor."""

import unittest

import numpy as np

from adjacent import probes
from layers import SEGMENTS
from merge_edit import merge
from patch_editor import arrays, window
from test_adjacent import plane


class PatchTest(unittest.TestCase):
    def setUp(self):
        self.grid = plane(100, 61)
        self.candidate = self.grid.copy()
        self.candidate[..., 2] += 12
        self.candidate[:2] = self.candidate[-2:] = -1
        self.candidate[:, :2] = self.candidate[:, -2:] = -1
        self.review = {
            "origin": [6, 6],
            "source": SEGMENTS[59],
            "scan": "20250728140407",
        }
        self.patch = self.candidate[6:55, 6:55].copy()

    def apply(self):
        return merge(self.grid, self.candidate, self.review, self.patch, 59)

    def test_copy_and_delete(self):
        self.patch[5, 6] = -1
        self.patch[7, 4, 2] += 0.25
        result = self.apply()
        np.testing.assert_array_equal(result[11, 12], -1)
        self.assertEqual(result[13, 10, 2], 112.25)
        self.assertEqual(self.candidate[11, 12, 2], 112)

    def test_mismatched_sources(self):
        self.review["source"] = SEGMENTS[58]
        with self.assertRaises(ValueError):
            self.apply()
        self.review["source"] = SEGMENTS[59]
        self.review["origin"] = [6, 7]
        with self.assertRaises(ValueError):
            self.apply()

    def test_out_of_range(self):
        for v in (np.nan, 99, 146):
            self.patch[21, 20, 2] = v
            with self.assertRaises(ValueError):
                self.apply()

    def test_bad_seam(self):
        self.patch[0, 4, 2] = 145
        self.candidate[5, 10, 2] = 101
        updated = self.apply()
        np.testing.assert_array_equal(updated[5:7, 10], -1)
        self.assertEqual(updated[7, 10, 2], 112)

    def test_indexing(self):
        mask, p, n = probes(self.grid)
        values = np.arange(len(p), dtype="f4")
        out = arrays(self.grid, mask, n, values, values, (30, 31))
        self.assertEqual(out["origin"], [6, 7])
        np.testing.assert_array_equal(out["p"][3, 1], self.grid[9, 8])
        self.assertEqual(
            out["rank"][-1, -1],
            100 * (len(p) - 1 - int(out["offsets"][-1, -1])) / len(p),
        )
        for bad in [(0, 0), (24, 24), (39, 35)]:
            with self.assertRaises(ValueError):
                window(mask, values, bad)
