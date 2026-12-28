import unittest

import numpy as np

from contact_control import hide
from slab import Sheet
from stagger import OFFSETS, combine, fit, grow, patch, project, propose, shift


def sheet(rows=16, cols=16, height=24, axis=0):
    return Sheet(axis, 5, 6, np.full((rows, cols), height, "f"), 0.5)


class TestStagger(unittest.TestCase):
    def test_offset_does_not_wrap(self):
        v = np.arange(3 * 5 * 7).reshape(3, 5, 7)
        self.assertIs(shift(v, 0), v)
        for phase in (4, "xy"):
            moved = shift(v, phase)
            k = OFFSETS[phase][0] // 4
            np.testing.assert_equal(moved[: 3 - k, :-1, :-1], v[k:, 1:, 1:])
            self.assertFalse(
                moved[3 - k :].any() or moved[:, -1].any() or moved[:, :, -1].any()
            )

    def test_projection_between_all_origins(self):
        for src in OFFSETS:
            for dest in OFFSETS:
                for axis in (0, 1):
                    s = sheet(8, 7, axis=axis)
                    y, x = np.indices(s.depth.shape)
                    s.depth[:] = 50 + 2 * y + x
                    r = project(s, src, dest)
                    a = s.xyz(OFFSETS[src])
                    b = r.xyz(OFFSETS[dest])

                    def residual(t, axis=axis):
                        return t[..., axis] - (2 * t[..., 2] + t[..., 1 - axis]) / 8

                    np.testing.assert_allclose(residual(b), residual(a)[0, 0])

    def test_missing_corner_cannot_be_interpolated(self):
        s = sheet()
        s.depth[2, 3] = 0
        self.assertEqual((project(s).depth == 0).sum(), 4)
        self.assertEqual((project(s, 4, "xy").depth == 0).sum(), 2)
        self.assertEqual((project(s, "xy", 0).depth == 0).sum(), 2)
        self.assertEqual((project(s, 0, 4).depth == 0).sum(), 4)

    def test_plane_estimate_and_discontinuity(self):
        y, x = np.indices((5, 5))
        h = 20 + y + 2 * x
        h[2, 2] = 0
        mid = np.array([2])
        val, loss, usable, _ = fit(h, mid, mid)
        self.assertAlmostEqual(val[0], 26)
        self.assertLess(loss[0], 0.02)
        self.assertTrue(usable[0])
        h[:, 3:] += 26
        self.assertFalse(fit(h, mid, mid)[2][0])

    def test_growth_follows_support_and_stops(self):
        v = np.zeros((54, 60, 62), "u1")
        for a in (0, 1):
            s = sheet(8, 8, 24, axis=a)
            m = v.swapaxes(1, 2) if a else v
            unsupported = grow(s, v, 4)
            self.assertLessEqual(max(unsupported.depth.shape), 10)
            m[:, :, 6] = 1
            grown = grow(s, v, 4)
            self.assertEqual(grown.depth.shape, (16, 16))
            self.assertEqual((grown.row, grown.column), (1, 2))
            m[:, :, 6] = 0
            np.testing.assert_equal(grow(s, v, 0).depth, s.depth)
        with self.assertRaises(ValueError):
            grow(s, v, -1)

    def test_candidate_vote_uses_axis_and_depth(self):
        s = sheet(8, 8)
        view = [sheet(8, 8, 25), sheet(8, 8, 42), sheet(8, 8, 24, 1)]
        self.assertEqual(list(propose([s], view, (40, 40, 40))), [(64, 0, 1)])
        self.assertEqual(list(propose([s], view, (40, 40, 40), 65)), [])

    def test_disagreements_block_propagation(self):
        d = sheet()
        grid = np.zeros_like(d.depth)
        grid[:, :8] = 24
        grid[:, 7] = 33
        d.depth[3, 2] = 0
        self.assertEqual(patch(grid, d.row, d.column, d), 0)
        self.assertFalse(grid[:, 8:].any())

    def test_contact_must_share_enough_faces(self):
        s = sheet(10, 10)
        other = sheet(10, 10)
        other.row += 8
        self.assertIs(combine(s, [other], 9.362), s)
        with self.assertRaises(ValueError):
            combine(s, [sheet(axis=1)], 9.362)

    def test_hidden_tile_is_absent_before_voting(self):
        s = sheet()
        damaged, (y, x, answer) = hide(s)
        self.assertEqual(np.count_nonzero(damaged.depth == 0), 100)
        self.assertTrue(s.depth.all())
        self.assertIsNone(hide(sheet(9, 9)))
        self.assertEqual(list(propose([damaged], [s], (48, 48, 48))), [(156, 0, 1)])
        out = combine(damaged, [sheet(16, 18, 25)], 9.362)
        y, x = y - out.row, x - out.column
        np.testing.assert_equal(out.depth[y : y + 10, x : x + 10], answer + 1)
        np.testing.assert_equal(out.depth[:, :16][damaged.depth > 0], 24)
        self.assertEqual(out.depth.shape, (16, 18))
