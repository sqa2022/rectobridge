import tempfile
import unittest
from pathlib import Path

import numpy as np

from face import for_archive, inner_face, slope
from face_book import frame, section
from face_score import nearest
from slab import Sheet, save, sheets


class WritingFace(unittest.TestCase):
    def test_compact_export_preserves_the_footprint(self):
        face = inner_face(self.sheet, self.ct, 7.91, [0, 30])
        face.depth[1, :2] = [0, 0.02]
        compact = for_archive(face, 7.91)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.zip"
            save(path, [20, 40, 60], [compact], {"scan": "test"})
            [(origin, _, read)] = list(sheets(path))
            np.testing.assert_array_equal(origin, [20, 40, 60])
            np.testing.assert_array_equal(read.depth > 0, face.depth > 0)
            np.testing.assert_array_equal(read.depth, compact.depth)
            np.testing.assert_allclose(read.depth[2:], face.depth[2:], atol=0.125)

    def test_cross_section_stops_at_missing_nodes(self):
        sheet = Sheet(0, 1, 1, np.full((3, 5), 20, "f"), 0.1)
        sheet.depth[1, 2] = 0
        self.assertEqual(len(section([sheet], 14)), 2)
        self.assertEqual(section([sheet], 4), [])

    def test_slice_choice_independent_of_ink_or_success(self):
        pts = np.array([[32, 13, 17], [32, 13, 18], [32, 27, 38]], float)
        labels = np.array([True, False, True])
        a = frame([33, 9, 12], self.ct, [self.sheet], [1, 20], pts, labels, 8)
        b = frame([33, 9, 12], self.ct, [], [1, 20], pts, ~labels, 8)
        self.assertEqual(a["z"], b["z"])
        self.assertEqual(len(a["marks"]), 2)
        self.assertEqual(b["hits"], [0, 0])

    def setUp(self):
        self.sheet = Sheet(0, 1, 1, np.full((5, 6), 32, "f"), 0.5)
        self.ct = np.full((64, 64, 64), 40, "u1")
        self.ct[:, :, 29:] = 115

    def test_center_selects_side_and_does_not_modify_source(self):
        first = inner_face(self.sheet, self.ct, 8.0, [0, 30], fixed=True)
        second = inner_face(self.sheet, self.ct, 8.0, [64, 30], fixed=True)
        np.testing.assert_allclose(self.sheet.depth, 32)
        np.testing.assert_allclose(first.depth, 29.5)
        np.testing.assert_allclose(second.depth, 34.5)
        self.assertGreater(first.area, 0)
        self.assertEqual(first.area, second.area)

    def test_gradients_never_cross_a_hole(self):
        depth = np.array([[0.0, 10.0, 14.0, 0.0, 39.0]])
        np.testing.assert_allclose(slope(depth, 1)[depth > 0], [0.5, 0.5, 0])
        self.sheet.depth[2, 2] = 0
        after = inner_face(self.sheet, self.ct, 8.0, [0, 30])
        np.testing.assert_array_equal(after.depth > 0, self.sheet.depth > 0)
        self.assertTrue(
            np.all(
                (after.depth[after.depth > 0] > 28)
                & (after.depth[after.depth > 0] < 30)
            )
        )

    def test_tangent_ray_and_unavailable_context(self):
        frozen = inner_face(self.sheet, self.ct, 8.0, [32, 32])
        np.testing.assert_array_equal(frozen.depth, self.sheet.depth)
        with self.assertRaises(ValueError):
            inner_face(self.sheet, self.ct, 8.0, [np.nan, 0])

    def test_projection_uses_both_axes_and_replaces_old_intercept(self):
        other = Sheet(1, 1, 1, np.full((5, 6), 28, "f"), 0.6)
        points = np.array([[29, 29, 23], [31, 27, 12], [2, 1, 2]], float)
        hits, err = nearest([self.sheet, other], points)
        np.testing.assert_equal(err, [1, 1, np.inf])
        np.testing.assert_equal(hits, [[29, 28, 23], [32, 27, 12], [2, 1, 2]])
        self.sheet.depth[2, 2] = 0
        self.assertFalse(np.isfinite(nearest([self.sheet], points[:1])[1][0]))
