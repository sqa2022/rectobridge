import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from seam_audit import evidence, review
from seam_view import frame, intersections


class Sections(unittest.TestCase):
    def test_edge_stays_in_central_plane(self):
        ends = np.array([[2801.0, 4231, 2007], [2803, 4232, 2019]])
        center, axes = frame(*ends)
        local = (ends - center) @ axes.T
        np.testing.assert_allclose(local[:, 2], 0, atol=1e-12)
        np.testing.assert_allclose(center + local @ axes, ends)
        self.assertLess(local[0, 0], local[1, 0])
        with self.assertRaises(ValueError):
            frame(ends[0], ends[0])

    def test_sliced_quad_and_missing_corner(self):
        mesh = np.array([[[0, 0, 4], [2, 0, 4]], [[0, 0, 8], [2, 0, 8]]], float)
        center = [0, 0, 6]
        lines = intersections(mesh, center, np.eye(3))
        self.assertEqual(len(lines), 2)
        self.assertEqual(sorted(q[0] for line in lines for q in line), [0, 1, 1, 2])
        mesh[0, 0, 2] = -1
        self.assertEqual(intersections(mesh, center, np.eye(3)), [])


class SeamEvidence(unittest.TestCase):
    def setUp(self):
        self.d2 = np.array(
            [
                [[0, 9], [9, 0]],  # either winding fits within 3
                [[0, 36], [64, 0]],  # one fits within 6
                [[0, np.inf], [np.inf, 0]],  # no common winding within 8
                [[1, 1], [1, 1]],  # same tie break at both ends
                [[0, 25], [16, 64]],  # one endpoint is outside 3
            ]
        )

    def test_thresholds(self):
        out = evidence(self.d2)
        self.assertEqual([int(x.sum()) for x in out.values()], [4, 1, 3, 1, 1, 1, 1])
        for key, flag in evidence(self.d2[:, ::-1]).items():
            np.testing.assert_array_equal(flag, out[key])
        np.testing.assert_array_equal(
            out["changed"], out["shared3"] | out["shared6_only"] | out["apart6"]
        )

    def test_review_written_in_order(self):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest) / "cases.csv"
            args = (
                path,
                np.arange(5),
                np.zeros((5, 2, 3)),
                [28, 29],
                self.d2,
                evidence(self.d2),
            )
            review(*args)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["strip"] for r in rows], ["2", "1", "0"])
            self.assertEqual([r["shared_radius"] for r in rows], [">8", "6.0", "3.0"])
            with self.assertRaises(FileExistsError):
                review(*args)

    def test_reject_invalid_inputs(self):
        for x in [
            self.d2[0],
            self.d2[:, :, :0],
            -self.d2,
            np.full_like(self.d2, np.nan),
        ]:
            with self.assertRaises(ValueError):
                evidence(x)
