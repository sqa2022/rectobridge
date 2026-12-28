import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from atlas_profiles import evaluate
from atlas_sample import acquire, bricks, centre, choose
from radial import Grid, Patch


class AtlasTest(unittest.TestCase):
    def test_prediction_does_not_use_own_tile(self):
        a = np.full((21, 64, 64), 100, "u1")
        a[12] = 150
        mask = np.ones((64, 64), bool)
        shift, stats = evaluate(a, mask)
        self.assertEqual(stats["cores"], 16 * 36)
        self.assertGreater(stats["adjusted"], stats["original"])
        a[:, 16:32, 16:32] = 0
        a[7, 16:32, 16:32] = 230
        other, _ = evaluate(a, mask)
        assert_array_equal(shift[16:32, 16:32], other[16:32, 16:32])
        self.assertFalse(np.array_equal(shift, other))

    def test_empty_field_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(np.zeros((21, 16, 16), "u1"), np.zeros((16, 16), bool))

    def test_trilinear_neighbours_across_blocks(self):
        p = np.array([[[127.1, 190, 260]]])
        n = np.array([[[0, 0, 1]]])
        self.assertEqual(
            bricks(p, n, np.array([[True]])),
            [(1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 1, 1)],
        )
        with self.assertRaises(ValueError):
            bricks(-p, n, np.array([[True]]))

    def test_missing_block_does_not_become_measurement(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("atlas_sample.get", side_effect=FileNotFoundError),
        ):
            self.assertEqual(
                acquire("0139", [(1, 2, 3)], Path(d), True), ["absent 0139/1_2_3"]
            )
            self.assertFalse((Path(d) / "PHerc0139/1_2_3").exists())
            with self.assertRaises(FileNotFoundError):
                acquire("0139", [(1, 2, 3)], Path(d), False)

    def test_bad_block_fails(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("atlas_sample.get", return_value=b"bad"),
            self.assertRaises(ValueError),
        ):
            acquire("0139", [(1, 2, 3)], Path(d), True)

    def test_point_lookup(self):
        grid = Grid(0)
        m = Patch(10, 11, np.full((51, 51), 8000, "u2"))
        self.assertEqual(centre(grid, m, side=80)[1:], (25, 25))
        m.radius[8, 9] = 0
        with patch("atlas_sample.sheets", return_value=[(grid, {}, m)]):
            self.assertEqual(choose(Path("."), (0, 11, 14))[:3], (0, 11, 14))
            for pos in [(0, 8, 9), (0, -1, 3), (0, 10, 51), (2, 0, 0)]:
                with self.assertRaises(ValueError):
                    choose(Path("."), pos)
