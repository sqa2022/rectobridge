import os
import unittest

import numpy as np
from extend_faces import Projector, agrees, assemble, frame, grow
from face_audit import seam


def patch(shift=0, depth=0):
    row, col = np.indices((24, 24))
    return np.stack(
        [1000 + (col + shift) * 8, 1000 + row * 8, 100 + depth + row * 0], -1
    ).astype("f")


class FrameTest(unittest.TestCase):
    def test_axis_recovery(self):
        g = patch()
        g[..., 2] += np.arange(24)[:, None] ** 2 / 25
        basis, _ = frame(g)
        np.testing.assert_allclose(basis, np.eye(3), atol=1e-6)

    def test_invalid_frame(self):
        g = patch()
        for q in (g[:1], g * 2, g[..., :2], np.full_like(g, np.nan)):
            with self.assertRaises(ValueError):
                frame(q)

    def test_audit_distinguishes_moved_vertex(self):
        g = patch()
        longer = np.concatenate((g, patch(24)[:, :6]), axis=1)
        np.testing.assert_array_equal(seam(g, longer), np.full(24, 8))
        longer[2, 3, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "moved"):
            seam(g, longer)

    def test_agreement_needs_all_three_cuts(self):
        self.assertTrue(agrees(np.zeros(50)))
        self.assertFalse(agrees(np.zeros(49)))
        for n, value in [(51, 2), (11, 4), (2, 7)]:
            self.assertFalse(agrees(np.r_[np.full(n, value), np.zeros(100 - n)]))


@unittest.skipUnless(
    os.getenv("PROJECT_LIB"), "build project_faces.cpp and set PROJECT_LIB"
)
class ProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = Projector(os.environ["PROJECT_LIB"])

    def test_overlap_extends_without_moving_original(self):
        a, b = patch(), patch(8)
        for i, (mesh, row) in enumerate(assemble([a, b], self.project)):
            self.assertEqual(row["added"], 24 * 8)
            np.testing.assert_array_equal(mesh[:, i * 8 : i * 8 + 24], [a, b][i])
            self.assertEqual(mesh.shape, (24, 32, 3))

    def test_adjacent_sheet(self):
        a = patch()
        out, used, more = grow(a, *frame(a), [patch(8, 10)], self.project)
        self.assertEqual((used, more), (0, 0))
        np.testing.assert_array_equal(out, a)

    def test_no_jump_across_missing_strip(self):
        a, b = patch(), patch(12)
        b[:, 12:14] = -1
        out, _, more = grow(a, *frame(a), [b], self.project)
        self.assertEqual(more, 0)
        np.testing.assert_array_equal(out, a)

    def test_multivalued_surface(self):
        a = patch()
        b = np.concatenate((a, patch(depth=3)[:, ::-1]), axis=1)
        q = self.project(b, 24, 24, *frame(a), 0)
        self.assertTrue(np.isnan(q).all())
