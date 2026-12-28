import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install PyTorch for the automatic tracer")
class RegionTest(unittest.TestCase):
    def setUp(self):
        self.row = {"zyx": [5, 6, 7], "blocks": [1, 1, 1]}

    def test_halo_preserves_location_and_thresholds_input(self):
        from incline_region import mask

        v = np.zeros((192, 192, 192), "u1")
        v[4, 5, 6] = 250
        v[-1, -1, -1] = 1
        with patch("incline_region.volume", return_value=v):
            first, out = mask(self.row, None, [7, 6, 5])
        np.testing.assert_array_equal(first, np.array([7, 6, 5]) * 768 - 256)
        self.assertEqual(out.shape, (320,) * 3)
        self.assertEqual(out[68, 69, 70], 1)
        self.assertEqual(out[255, 255, 255], 1)
        self.assertEqual(out.sum(), 2)

    def test_reject_unknown_blocks_before_io(self):
        from incline_region import mask

        for block in ([5, 6, 7], [7, 6, 4], [7, 6, 6], [7, 6], [7, 6, 5.0]):
            with self.subTest(block=block), self.assertRaises(ValueError):
                mask(self.row, None, block)

    def test_selects_by_centres_with_stable_tie_break_and_global_rays(self):
        from incline_transfer import select

        with tempfile.TemporaryDirectory() as d:
            refs = []
            for i, k in enumerate((8, 7, 8, 7)):
                ref = np.zeros((48, 112, 3), dtype=float)
                ref[24, 56] = np.array([k, 6, 5]) * 768 + 1
                np.save(Path(d) / str(i), ref)
                refs.append((str(i), np.ones((1, 3)), np.ones((1, 3))))
            with patch("incline_transfer.references", return_value=refs):
                block, group = select(Path(d), None, self.row)
            np.testing.assert_array_equal(block, [7, 6, 5])
            self.assertEqual([r[0] for r in group], ["1", "3"])
            np.testing.assert_array_equal(group[0][1][0], block * 768 + 1)
            with (
                patch("incline_transfer.references", return_value=[]),
                self.assertRaises(ValueError),
            ):
                select(Path(d), None, self.row)

    def test_companion_filters_upper_bound_and_missing_points(self):
        from incline_union import companion

        sheets = []
        for k, value in enumerate((511, 512, 1791, 1792)):
            sheet = SimpleNamespace(xyz=lambda origin: np.full((1, 1, 3), origin))
            sheets.append((value, k, sheet))
        with patch("incline_union.sheets", return_value=sheets):
            self.assertEqual([k for k, _ in companion(None, [1, 1, 1])], [1, 2])

    def test_peer_comparison_uses_one_surface_per_strip(self):
        from incline_peer import comparison, matched

        rows = [
            {"id": "a", "n": 3, "at3": 2, "single3": 2},
            {"id": "b", "n": 3, "at3": 1, "single3": 1},
        ]

        def rays(dist, counts):
            return SimpleNamespace(
                ids=("b", "a"), stride=3, best=np.array(dist), single=np.array(counts)
            )

        local = rays([0, 1, 5, 2, 4, 4], [2, 1])
        other = rays([5, 0, 1, 4, 0, 5], [1, 1])
        r = comparison("S", rows, local, other)
        self.assertEqual((r["together_any"], r["together_one"]), (5, 3))
        self.assertEqual((r["local_one_wins"], r["local_one_losses"]), (1, 1))
        self.assertEqual(r["together_any_wins"], 1)
        with self.assertRaises(ValueError):
            matched(rows * 2, local.ids, 3)
        with self.assertRaises(ValueError):
            matched(rows, local.ids, 4)

    def test_mark_window_keeps_voxels_aligned(self):
        from incline_mark import window

        origin = np.array([1024, 2048, 3072])
        v = np.zeros((192, 192, 192), "u1")
        point = origin + 4 * np.array([81, 90, 99])
        v[99, 90, 81] = 1
        patch3d, offset = window(v, origin, point)
        self.assertEqual(patch3d.shape, (96, 96, 96))
        np.testing.assert_array_equal(offset + 4 * np.argwhere(patch3d)[0, ::-1], point)
        with self.assertRaises(ValueError):
            window(v, origin, origin)

    def test_picker_rejects_mixed_acquisitions(self):
        import json
        from zipfile import ZipFile

        from bands import REGIONS
        from incline_pick import grids

        info = REGIONS["PHerc0490A"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "survey.zip"
            with ZipFile(path, "x") as f:
                f.writestr("index.json", json.dumps({"source": REGIONS["PHerc0490B"]}))
            with self.assertRaisesRegex(ValueError, "Different survey scan"):
                next(grids(Path(tmp), path, info))

    def test_repeat_is_required_to_reproduce_both_scores(self):
        from incline_union import validate

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "scroll",
                        "strips",
                        "nodes",
                        "charts",
                        "extended_at3",
                        "extended_single3",
                        "previous_at3",
                        "previous_single3",
                    ]
                )
                w.writerow(["S", 1, 336, 8, 150, 120, 145, 94])
            data = {
                "scroll": "S",
                "strips": 1,
                "n": 336,
                "local_grids": 8,
                "local": 150,
                "local_one": 120,
                "long": 145,
                "long_one": 94,
            }
            validate(data, path)
            for key in data:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate({**data, key: 0}, path)
