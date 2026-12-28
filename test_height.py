import unittest
from pathlib import Path

import numpy as np

from height import GRID, OVERLAP, STEP, manifest, windows
from height_book import edges
from height_check import crossings, summarize
from height_join import STRIDE, crop, inspection, proposals, stack
from radial import Patch


def section(radius, row=76, top=20, width=32):
    return Patch(row, top, np.full((42, width), 8 * radius, dtype="u2"))


class TestHeight(unittest.TestCase):
    def test_overlap_and_short_last_block(self):
        x = np.arange(STEP * 3 + 60)
        out = list(windows([x[j : j + STEP] for j in range(0, len(x), STEP)]))
        self.assertEqual(len(out), 4)
        for i, (lo, p) in enumerate(out):
            self.assertEqual(lo, max(0, i * STEP - OVERLAP))
            np.testing.assert_equal(p, x[lo : (i + 1) * STEP + OVERLAP])
        np.testing.assert_equal(out[1][1][-OVERLAP * 2 :], out[2][1][: OVERLAP * 2])

    def test_one_owner(self):
        a, b = section(120), section(121)
        p = stack(crop(a, 0), crop(b, 1))
        self.assertEqual((p.row, p.column, p.radius.shape), (76, 20, (42, 32)))
        np.testing.assert_equal(p.radius[:20], 960)
        np.testing.assert_equal(p.radius[20:], 968)
        self.assertIsNone(crop(a, 2))

    def test_visible_votes_and_withheld_rows(self):
        a, b = section(120), section(120)
        other = section(200)
        got = list(proposals([a], [other, b], STRIDE))
        self.assertEqual(got, [(0, 1, 19 * 32)])
        self.assertEqual(inspection(a, b, STRIDE)["accepted"], 1)
        b.radius[18:23] = 8 * 200
        self.assertEqual(got, list(proposals([a], [other, b], STRIDE)))
        self.assertEqual(inspection(a, b, STRIDE)["accepted"], 0)

    def test_radial_fold_at_the_cut(self):
        a = section(120)
        a.radius[20:] = 8 * 145
        self.assertEqual(inspection(a, a, STRIDE)["accepted"], 0)

    def test_unobserved_regions_stay_empty(self):
        a, b = section(120), section(120, top=32)
        p = stack(crop(a, 0), crop(b, 1))
        self.assertFalse(p.radius[:20, -12:].any())
        self.assertFalse(p.radius[20:, :12].any())
        with self.assertRaises(ValueError):
            stack(a, b)

    def test_center_on_half_steps_matches_the_book(self):
        p = section(620)
        p.radius[19, 5] = 0
        ((edge, a, b, u),) = list(crossings(p))
        ((row, v),) = list(edges(p))
        np.testing.assert_equal(v[:, 0], np.delete(np.arange(20, 51), [4, 5]))
        self.assertEqual(edge, row)
        np.testing.assert_allclose((b + a)[:, 2] * 0.5, edge * 8 - 4)
        np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1)
        xy = a[:, :2] - [GRID.cx, GRID.cy]
        np.testing.assert_allclose(xy, u[:, :2] * 620)

    def test_shared_probe_denominator(self):
        counts = summarize(np.array([[1, 1, -1, 0], [0, -1, 1, 0], [0, 1, 1, 1]]))
        self.assertEqual(counts, {"available": 2, "center": 1, "inner": 0, "outer": 1})

    def test_published_block_inventory(self):
        m = manifest(Path(__file__).parent / "results" / "height-inputs.csv")
        self.assertEqual(len(m), 1081)
        self.assertEqual(sum(size for size, _ in m.values()), 540588851)
