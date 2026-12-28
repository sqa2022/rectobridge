"""Small independent checks of registration, CT sampling, calibration and filtering."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from join_angle import ACROSS, AFTER, BEFORE, angles, paths, ranges
from join_report import GRID, auc, cutoffs, weighted_curve
from join_scan import CODEC, crop, keys, sample
from join_screen import area, pieces
from join_section import portion, surface, wide_selection
from join_sites import centres, nearest
from join_trace import coverage, profiles


class CTTest(unittest.TestCase):
    def test_native_frame(self):
        np.testing.assert_equal(centres([1.5, 5.5, 9.5], "PHerc0332"), [0, 1, 2])
        np.testing.assert_equal(centres([3, 4, 5], "PHerc0139"), [3, 4, 5])

    def test_chunk_boundary_and_axis_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "s"
            p.mkdir()
            for x in (0, 1):
                data = np.zeros((128, 128, 128), np.uint8)
                data[5, 7] = np.arange(128) + 128 * x
                (p / f"0_0_{x}").write_bytes(CODEC.encode(data))
            lo = np.array([127, 6, 4])
            hi = np.array([129, 8, 6])
            self.assertEqual(keys(lo, hi), {(0, 0, 0), (0, 0, 1)})
            img = crop(root, "s", lo, hi)
            self.assertAlmostEqual(
                sample(img, np.array([[127.25, 7, 5]]), lo)[0], 127.25
            )
            with self.assertRaises(FileNotFoundError):
                crop(root, "s", [0, 0, 128], [1, 1, 129])

    def test_known_gradient_and_missing(self):
        yy, xx = np.mgrid[:31, :31]
        x = np.array([[1.0, 0.0, 0.0]])
        y = np.array([[0.0, 1.0, 0.0]])
        z = np.array([[0.0, 0.0, 1.0]])
        start = np.full((1, 3), 10.0)
        end = start + 8 * x
        for slope in [0, 1, 2]:
            field = np.stack([10 + xx * slope + i for i in range(len(yy))])
            score = angles(field, 0, start, end, z, y)
            self.assertAlmostEqual(
                float(score[0]), np.degrees(np.arctan(slope)), places=4
            )
        field[10] = 0
        self.assertTrue(np.isnan(angles(field, 0, start, end, z, y)[0]))
        self.assertTrue(np.isnan(angles(field, 0, start, start, z, y)[0]))
        self.assertTrue(np.isnan(angles(np.ones_like(field), 0, start, end, z, y)[0]))

    def test_offsets_cartesian(self):
        q = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]], float)
        _, e, n = np.eye(3)
        p, r, _, _ = paths(q, e, n, e, n, [16, 2, 4], 10)
        np.testing.assert_equal(r[[BEFORE, ACROSS, AFTER]], [q[1], q[2], q[3]])
        np.testing.assert_equal(r[ACROSS + 5], [20, 0, -10])
        np.testing.assert_equal(p[ACROSS + 6], q[1])
        np.testing.assert_equal(r[-1], [16, 2, 4])
        cells = np.stack([q - e, q + e])
        low, high = ranges(
            {"scan": "PHerc0139", "xyz": cells[None], "alt": np.array([[16, 2, 4]])}
        )
        self.assertTrue((low[0] < r.min(0) - 6).all())
        self.assertTrue((high[0] > r.max(0) + 6).all())

    def test_balance_by_seam(self):
        v = np.array([10, 10, 10, 25])
        curve = weighted_curve(v, np.array([0, 0, 0, 1]))
        self.assertEqual(curve[GRID == 25].item(), 0.5)
        self.assertEqual(curve[GRID == 10].item(), 1.0)
        self.assertEqual(auc([1, 2], [2, 3]), 0.875)

    def test_holdout_excludes_own_data(self):
        s = {
            "kind": np.array(["join"]),
            "left": np.array(["a"]),
            "right": np.array(["b"]),
        }

        def one(angle):
            t = np.zeros((1, 20))
            t[:, [5, 6]] = angle
            return s, t

        runs = {"a": one(11), "b": one(24), "c": one(24)}
        self.assertEqual(cutoffs(runs)["a"], 24)
        runs["a"] = one(44)
        self.assertEqual(cutoffs(runs)["a"], 24)

    def test_nearest_ties_and_strata(self):
        _, j = nearest([[0.0, 0.0, 0.0]], np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))
        self.assertEqual(j.item(), 0)
        data = {
            "kind": np.array(["join", "other", "join", "join"]),
            "left": np.array(["u"] * 4),
            "right": np.array(["v"] * 4),
            "address": np.zeros((4, 4), int),
            "closest": np.ones((4, 2), int),
        }
        self.assertEqual(wide_selection(data), [2])

    def test_cell_raster_does_not_wrap(self):
        y, x = np.mgrid[:4, :5]
        grid = np.stack([x, y, np.ones_like(x)], -1)
        cells = portion((grid, None, np.ones((3, 4), bool)), -1, -2, 3, 4)
        self.assertTrue(np.isnan(cells[0]).all())
        self.assertTrue(np.isnan(cells[:, :2]).all())
        p, n = surface(cells[1:, 2:])
        np.testing.assert_allclose(p[0, 0], [1 / 32, 1 / 32, 1])
        np.testing.assert_allclose(p[-1, -1], [2 - 1 / 32, 2 - 1 / 32, 1])
        np.testing.assert_allclose(n[..., 2], 1)
        self.assertEqual(area(*grid[[0, 0, 1, 1], [0, 1, 1, 0]]), 1)

    def test_trace_splits_at_missing_samples(self):
        cells = np.tile(
            np.array([[[0.0, 0.0, 0.0], [16, 0, 0]], [[0.0, 1.0, 0.0], [16, 1, 0]]]),
            (3, 1, 1, 1),
        )
        ok, pts = profiles(cells)
        self.assertTrue(ok.all())
        np.testing.assert_equal(pts[0, 0, 36], [0.5, 0.5, 0])
        pic = np.ones((73, 48), np.uint8)
        pic[:, 10] = 0
        a, b, c = coverage("PHerc0139", cells, pic)
        self.assertAlmostEqual(a, 48 * 0.009362, places=5)
        self.assertAlmostEqual(b, 47 * 0.009362, places=5)
        self.assertAlmostEqual(c, 37 * 0.009362, places=5)

    def test_split_strip_at_lost_support(self):
        names = [f"PHerc0139_t{i:03d}" for i in [4, 3, 2, 1]]
        seam = np.array([[3 * i, 7, 4 * i, 1] for i in range(8)])
        doc = {
            "scroll": "PHerc0139",
            "scan": "20250728140407",
            "sources": names,
            "vertices": [100] * 4,
            "faces": [70] * 4,
            "bridges": [seam.tolist()] * 3,
        }
        sites = {
            "left": np.repeat(names[:-1], 8),
            "right": np.repeat(names[1:], 8),
            "kind": np.repeat("join", 24),
            "address": np.tile(seam, (3, 1)),
        }
        use = np.ones(24, bool)
        use[10] = False
        result = list(pieces(doc, sites, use))
        self.assertEqual([x["sources"] for x in result], [names[:2], names[2:]])
        self.assertEqual(len(doc["bridges"]), 3)


if __name__ == "__main__":
    unittest.main()
