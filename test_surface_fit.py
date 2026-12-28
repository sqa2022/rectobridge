"""Regression tests for normal shifts, sparse field boundaries and CT anchors."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numcodecs import blosc

from crossing_ct import HALF, blocks
from fibre_report import report
from flat_scan import addresses, from_blocks, inverse
from flat_sections import frames
from outer_planes import U, matched, points, refine, sample, separate
from profile_fit import adjust, features
from readable_area import measure
from reading_room import packed
from register_turns import register
from repair import write_mesh
from sheet_field import Field, build
from surface_detail import change
from surface_fit import cells, normals, safe_shift
from surface_release import reversals, review
from surface_score import pair


class Ridge:
    def sample(self, q, n, half, step):
        z = q[..., 2, None] + n[..., 2, None] * np.arange(-half, half + 1) * step
        return np.where(abs(z - 10) < 0.1, 255, 0).astype("u1")


def plane(size=6):
    y, x = np.indices((size, size))
    return np.stack((x + 8, y + 9, np.full_like(x, 10)), 2).astype("f")


class Shifts(unittest.TestCase):
    def test_common_fibres(self):
        def section(names):
            data = {
                "per_fibre": [[s, 8, 6, 1, 2, 4, 6, 1, 1, 2, 3] for s in names],
                "fibres": len(names),
                "samples": 8 * len(names),
            }
            return {"VOLUTA": data, "hybrid": data}

        rows = report(section("ab"), section("bc"), section("abcd"))
        self.assertEqual(rows[-1]["samples"], 8)
        self.assertEqual(rows[-1]["turn25"], 2)
        bad = section("abcd")
        bad["hybrid"] = section("bacd")["hybrid"]
        with self.assertRaises(ValueError):
            report(section("ab"), section("bc"), bad)

    def test_constant_shift_with_a_hole(self):
        q = plane(15)
        q[7, 7] = -1
        d = (q[..., 2] > 0).astype("f")
        step = change(q, normals(q), d, "hybrid")
        np.testing.assert_allclose(step, d, atol=1e-5)
        self.assertEqual(step[7, 7], 0)

    def test_four_corner_rule(self):
        q = plane(4)
        marks = np.ones(q.shape[:2], "u1")
        marks[0, 0] = 2
        review = np.zeros_like(marks)
        review[2, 2] = 1
        areas = measure(q, marks, review)
        single = (9.362 / 10000) ** 2
        np.testing.assert_allclose(list(areas.values()), np.array([9, 8, 4]) * single)

    def test_registration_direction_and_residual(self):
        warp = {
            "centre": [0, 0, 0],
            "scale": 2.0,
            "control_points": [[0, 0, 0]],
            "weights": [[0, 1, 0]],
            "affine": np.zeros((4, 3)),
        }
        inverse = dict(warp, weights=[[0, 0, 0]])
        fit = {
            "transformation_matrix": [[-2, 0, 0, 10], [0, -2, 0, 15], [0, 0, 2, 1]],
            "deformation": dict(warp, inverse=inverse),
        }
        p = np.array([[3, 4, 0]], "f")
        np.testing.assert_allclose(register(p, fit, inverse=False), [[4, 4.5, 1]])
        np.testing.assert_allclose(
            register(np.array([[4, 7, 1]]), fit, inverse=True), p
        )

    def test_holes(self):
        q = plane()
        q[3, 3] = -1
        self.assertEqual(cells(q).sum(), 21)
        n = normals(q)
        np.testing.assert_array_equal(n[3, 3], np.zeros(3))
        w = features(Ridge(), q[:1, 0], n[:1, 0])
        self.assertEqual(w.shape, (1, 29))
        d = adjust(Ridge(), q, n, np.ones(w.shape[1]))
        self.assertEqual(d[3, 3], 0)
        self.assertLessEqual(abs(d).max(), 3)
        self.assertFalse(review(Ridge(), q).any())

    def test_both_diagonals(self):
        for corner in [(2, 2), (3, 2), (2, 3), (3, 3)]:
            q = plane()
            d = np.zeros(q.shape[:2], "f")
            d[corner] = 2
            n = normals(q)
            n[corner] = [1, 0, 0]
            self.assertGreater(reversals(q, q + d[..., None] * n)[0], 0)
            fixed = safe_shift(q, n, d)
            self.assertEqual(reversals(q, q + fixed[..., None] * n), (0, 0))
            self.assertEqual(fixed[corner], 0)

    def test_collapsed_source(self):
        q = plane()
        q[1, 1] = q[1, 0]
        n = normals(q)
        d = safe_shift(q, n, np.ones(q.shape[:2]))
        self.assertEqual(d[1, 0], 0)
        self.assertEqual(d[1, 1], 0)
        self.assertGreater(reversals(q, q + d[..., None] * n)[1], 0)

    def test_move_rechecks_neighbours(self):
        q = plane(4)
        n = np.zeros_like(q)
        n[..., 0] = 1
        d = safe_shift(q, n, np.tile([3.0, 2.0, 2.0, 2.0], (4, 1)))
        self.assertEqual(reversals(q, q + d[..., None] * n), (0, 0))

    def test_empty_support(self):
        q = plane()
        q[..., 2] = 18
        self.assertTrue((review(Ridge(), q) > 0).all())

    def test_shift_file_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = plane()
            q[2, 2] = -1
            write_mesh(root / "PHerc0139_t001", q)
            np.save(root / "t001.npy", np.ones(q.shape[:2]))
            with self.assertRaises(ValueError):
                pair(root, root, 1)

    @unittest.skipUnless(
        os.getenv("FIELD_LIB"), "Build the field library to test trilinear sampling"
    )
    def test_sparse_boundary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            v = np.zeros((192, 192, 192), "u1")
            v[1, 3, -1] = 255
            (root / "0_0_0").write_bytes(blosc.compress(v, b"zstd", 1))
            build(root, [(0, 0, 0)], root / "cache", 2)
            field = Field(root / "cache", os.environ["FIELD_LIB"])
            pts = np.array(
                [[382, 6, 2], [383, 6, 2], [0, 0, -1], [1, 3, 191], [400, 6, 2]]
            )
            # A query at the outer boundary has no next interpolation plane.
            self.assertFalse(field.sample(pts).any())
            pts2 = np.array([[381, 6, 2], [380, 6, 2]])
            np.testing.assert_array_equal(field.sample(pts2).ravel(), [128, 0])
            with self.assertRaises(ValueError):
                field.sample(pts2, half=1)
            del field


class Windows(unittest.TestCase):
    def test_flat_stations_share_the_same_section(self):
        class Raw:
            def plane(self, z, lo, hi):
                return np.indices(tuple(hi - lo))[0].astype("f") + z

        y, x = np.indices((20, 40))
        sheet = np.stack((x + 100, y * 0 + 200, 120.25 + y), axis=2).astype("f")
        alternate = sheet + np.array([0, 2, 0], "f")
        views = list(frames(sheet, alternate, sheet, Raw(), radius=8))
        self.assertEqual(
            [row["pixel"] for row in views], [[10, 10], [20, 10], [30, 10]]
        )
        mirrored = list(frames(sheet, alternate, sheet, Raw(), radius=8, flip=True))
        self.assertEqual([v["pixel"] for v in mirrored], [[9, 10], [19, 10], [29, 10]])
        for shown, original in zip(mirrored, reversed(views)):
            self.assertEqual(shown["xyz"], original["xyz"])
            self.assertEqual(shown["paths"], original["paths"])
        for v in views:
            base, other, aligned = v["paths"]
            self.assertEqual(base, aligned)
            self.assertTrue(base)
            self.assertEqual(other[0][0][1] - base[0][0][1], 2)

    def test_parallel_rays(self):
        line = np.array([[[10.0, 120.0], [230, 120]]])
        self.assertTrue((sample(line, np.eye(2)) == 0).all())
        self.assertTrue(
            np.isnan(sample(np.concatenate([line, line + 1]), np.eye(2))).all()
        )

    def test_only_first_last(self):
        plane = np.zeros((241, 241), "f")
        plane[HALF + 3] = 200
        baseline = np.zeros((13, len(U)))
        refined = refine(baseline, np.eye(2), plane, plane)
        self.assertTrue((refined == 3).all())
        n, _, _, before, after, _, _ = matched(
            plane, points(np.eye(2), baseline[6]), points(np.eye(2), refined[6])
        )
        self.assertEqual((before, after), (n, 0))

    def test_no_collision(self):
        a = np.array([0.0, 10, np.nan, 1])
        b = np.array([5.0, 7, 11.0, 1])
        x, y = separate(a, b, a + 5, b - 5)
        self.assertLess(x[0], y[0])
        self.assertTrue(np.isnan(x[2]))
        np.testing.assert_array_equal(x[[1, 3]], a[[1, 3]])
        np.testing.assert_array_equal(y[[1, 3]], b[[1, 3]])

    def test_ct_span(self):
        keys = list(blocks())
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(0 <= a < b <= 128 for _, _, _, a, b in keys))
        self.assertLess(sum((b - a) * 16384 for _, _, _, a, b in keys), 10 * 1024**2)

    def test_coordinate_round_trip(self):
        y, x = np.mgrid[0:17:4, 0:21:4]
        uv = np.stack((x + 0.25 * y, y)).astype(float)
        rc, ok = addresses(uv, 4, (8, 8), (8, 8))
        self.assertTrue(ok.all())
        np.testing.assert_allclose(rc[:, 4, 4], [8, 8], atol=1e-5)
        with self.assertRaises(ValueError):
            list(inverse(uv[:, ::-1], 4, 0, 0, 4, 4))

    def test_missing_fraction_of_a_voxel(self):
        # At x=127.001 a byte mask rounds 99.9% coverage to a full pixel.
        q = np.array([[[127, 32, 32], [127.001, 32, 32]]], "f")
        n = np.zeros_like(q)
        n[..., 2] = 1
        with TemporaryDirectory() as tmp:
            np.full((128,) * 3, 90, "u1").tofile(Path(tmp) / "0_0_0")
            slab, ok = from_blocks(Path(tmp), q, n, q[..., 2] > 0)
        np.testing.assert_array_equal(ok, [[True, False]])
        self.assertTrue((slab[:, 0, 0] == 90).all())
        self.assertFalse(slab[:, 0, 1].any())

    def test_unreadable_brick(self):
        q = plane()
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            from_blocks(Path(tmp), q, normals(q), q[..., 2] > 0)

    def test_reader_coordinates(self):
        import base64

        p = plane()
        p[0, 0] = [-1, -1, -1]
        t = packed(p, p[..., 2] > 0, np.zeros((6, 6, 2)), 2)
        a = np.frombuffer(base64.b64decode(t["data"]), "<u2").reshape(3, 3, 4)
        self.assertTrue((a[0, 0] == 0).all())
        np.testing.assert_array_equal(a[1, 1, :3], [40, 44, 20])


if __name__ == "__main__":
    unittest.main()
