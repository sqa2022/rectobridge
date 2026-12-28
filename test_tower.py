import os
import unittest
from unittest.mock import patch

import numpy as np

from band_join import chain, proposed, sector_width
from bands import BANDS
from fan_join import assemble, close, compatible, supported
from radial import Grid, Patch
from roll import paths
from tower import columns, pack_slabs, stack
from tower_check import lines, locations, shortlist
from tower_core import crop
from tower_pick import using_marks
from tower_score import Span


class Tower(unittest.TestCase):
    def test_no_disordered_or_cross_scan_stacks(self):
        a, b, c, d = BANDS
        self.assertEqual(stack([a, b, c]), ("PHerc0175A", 7))
        for seq in ([a, c], [b, a], [d, b], [a, a]):
            self.assertRaises(ValueError, stack, seq)
        self.assertRaises(ValueError, sector_width, Grid(5, angles=60), 8)

    def test_packed_columns_keep_original_indices_and_slab_order(self):
        class K:
            def __init__(self):
                self.sector = 0

            def sample(self, group, xy, angles, radii, step):
                v = np.empty((192, angles, 1), "u1")
                v[:, :, 0] = np.arange(angles) + group
                return v

            def trace(self, packet, section, **kw):
                a = self.sector
                self.sector += 1
                np.testing.assert_array_equal(
                    packet[[0, 192], 0, 0], [8 * a, 8 * a + 40]
                )
                return [np.array([[2, 0], [384, 0], [767, 0]])]

        g = Grid(10, angles=12)
        k = K()
        with (
            patch("tower.RADII", 8),
            patch("tower.assemble", side_effect=lambda v: v),
            patch("tower.patches", side_effect=lambda p, g, m: p),
        ):
            buffers = pack_slabs(k, [0, 40], g, 3)
            a, b, c = columns(k, buffers, g)
        self.assertEqual(buffers, [[], [], []])
        for j, t in enumerate([a, b, c]):
            np.testing.assert_array_equal(t[:, 0], np.array([2, 1152, 2295]) + 4 * j)

    def test_click_is_independent_of_reference_geometry(self):
        y, x = np.indices((5, 6))
        g = np.stack([x, y, x * 0 + 10], -1)
        lib = os.getenv("RADIAL_DISTANCE")
        if not lib:
            self.skipTest("Set RADIAL_DISTANCE to the compiled distance library")
        p = [[2.1, 1.4, 10]]
        ids, _, chosen = using_marks(lib, p, [g + [0, 0, 1], g])
        self.assertEqual(ids[0], 1)
        np.testing.assert_array_equal(chosen, g)
        refs = [
            ("id", np.array([[1, 1, 4.0], [1, 2, 4.0]]), np.array([[0.0, 0, 1]] * 2))
        ]
        ids, counts, _ = using_marks(lib, p, [g - [0, 0, 6], g], refs)
        self.assertEqual((ids[0], counts[0]), (1, 0))
        ids, _, chosen = using_marks(lib, [[50, 50, 50]], [g])
        self.assertIsNone(chosen)
        self.assertEqual(ids[0], -1)

    def test_two_halves_must_be_on_the_same_patch(self):
        s = Span(np.array([[1, 2, 13, 19, 28, 30], [1, 2, 3, 4, 5, 6]]), 15)
        for a in ([2, 0, 0, 0, 12, 12], [12, 12, 0, 0, 1, 2]):
            s.measure(np.array([a, a]))
        [r] = s.rows(15)
        self.assertEqual((r["before"], r["after"], r["both6"]), (2, 2, 0))
        s.measure(np.full((2, 6), 5))
        s.measure(np.array([[1, 8, 9, 9, 1, 1]] * 2))
        [r] = s.rows(15)
        self.assertEqual((r["both3"], r["both6"]), (0.5, 1))

    def test_reading_across_four_mask_blocks(self):
        boxes = [[(10, 0, 0), (20, 1, 1), (30, 0, 1), (40, 1, 0)]]
        with patch(
            "tower_core.decode", side_effect=lambda k: np.full((192, 192, 192), k, "u1")
        ):
            (i, j), v = crop(boxes, 768, 768, 32)
        self.assertEqual((i, j), (704, 704))
        np.testing.assert_array_equal(v[0, 15:17, 15:17], [[10, 30], [40, 20]])
        self.assertRaises(ValueError, crop, boxes, 4, 4, 32)


def piece(y, x, h, r=100):
    return Grid(128, angles=160), {"cm2": 0}, Patch(y, x, np.full((h, 40), 8 * r, "u2"))


class Branch(unittest.TestCase):
    def test_split_rim_goes_through_zero(self):
        items = [piece(0, 120, 84), piece(0, 0, 40), piece(44, 0, 40)]
        edges = list(proposed(items, 4, supported))
        self.assertEqual(len(edges), 2)
        [(p, area, ids)] = assemble(items, edges, 4)
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual((p.column, p.radius.shape), (120, (84, 80)))
        self.assertFalse(p.radius[40:44, 40:].any())
        self.assertTrue(p.radius[40:44, :40].all())
        self.assertGreater(area, 0)
        single = list(chain(items, paths(proposed(items, 4)), 4))
        self.assertEqual(len(single), 2)

    def test_short_secondary_and_overlap(self):
        items = [piece(0, 120, 84), piece(0, 0, 40), piece(44, 0, 30)]
        self.assertEqual(len(list(proposed(items, 4, supported))), 1)
        items[2] = piece(28, 0, 40)
        edges = list(proposed(items, 4, supported))
        self.assertTrue(close(items[1][2], items[2][2]))
        self.assertEqual(len(list(assemble(items, edges, 4))), 2)
        self.assertFalse(compatible({0: 0}, {1: 1}, [piece(0, 0, 40)[2]] * 2, 40, {}))

    def test_no_contacts_through_holes(self):
        p = Patch(0, 0, np.eye(10, dtype="u2"))
        q = Patch(0, 0, np.eye(10, k=3, dtype="u2"))
        self.assertFalse(close(p, q))
        self.assertTrue(close(p, Patch(1, 0, q.radius)))

    def test_face_probes_use_unobserved_midpoints(self):
        g = Grid(128, angles=24, cx=40, cy=40)
        p = Patch(0, 4, np.full((4, 5), 800, "u2"))
        p.radius[0, 1] = 0
        a, b = lines(g, p, 6, [144])
        self.assertEqual(a[:2], ("angle", 6))
        self.assertEqual(b[:2], ("z", 144))
        q = locations(g, p, *a[2:])
        self.assertEqual(q.shape, (2, 3, 3))
        np.testing.assert_allclose(q[:, 1, 2], [140, 148])
        np.testing.assert_allclose(
            np.linalg.norm(q[0, :, :2] - 40, axis=1), [88, 100, 112]
        )
        np.testing.assert_allclose(locations(g, p, *b[2:])[:, :, 2], 140)

    def test_skip_unchecked_and_ambiguous_exports(self):
        records = [{"name": "a", "cm2": 4}, {"name": "b", "cm2": 1}]
        src = {"groups": [[1], [2, 3]], "bands": ["x", "y"]}
        a = {"sheet": "a", "axis": "z", "center": 3, "inner": 3, "outer": 1}
        b = {"sheet": "b", "axis": "z", "center": 4, "inner": 3, "outer": 1}
        self.assertFalse(shortlist(records, src, [a, b], 4))
        self.assertEqual(
            list(shortlist(records, src, [a, b, dict(b, axis="angle")], 1)), [1]
        )
