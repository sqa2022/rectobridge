import base64
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from panel_gallery import sample as gallery_sample
from passage_score import Runs
from radial import Grid, Patch, save
from roll_paths import archives, audit, chains, verify
from roll_transfers import displaced, witnesses
from turn_test import reference
from winding_fields import tiles
from winding_jumps import phase, windows
from winding_panel import interpolate, inverse, lattice, pack, read, resample
from winding_phase import bracket, section
from winding_phase import read as measure
from winding_view import section as slice_at


class TestPaths(unittest.TestCase):
    def test_disconnected_and_single_maps(self):
        links = [{"left": "b", "right": "a"}, {"left": "c", "right": "b"}]
        self.assertEqual(chains("abcd", links), [["c", "b", "a"], ["d"]])
        for a, b in [("a", "c"), ("b", "d"), ("d", "a"), ("d", "z")]:
            with self.assertRaises(ValueError):
                chains("abcd", links + [{"left": a, "right": b}])

    def test_reversed_windings_and_shared_area(self):
        record = {
            "maps": {"w+001": {"area": 60}, "w+000": {"area": 80}},
            "links": [{"left": "w+001", "right": "w+000", "duplicate": 5}],
            "unique_mm2": 135,
            "native_largest_mm2": 80,
            "joined_largest_mm2": 135,
        }
        self.assertEqual(audit("PHerc0125", record)["off_order"], 0)
        self.assertEqual(audit("PHerc1451", record)["off_order"], 1)
        record["unique_mm2"] = 140
        with self.assertRaises(ValueError):
            audit("PHerc0125", record)

    def test_digest(self):
        self.assertEqual(len(archives()), 21)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "sample"
            file.write_bytes(b"abc")
            record = {
                "source": "sw",
                "archive": "sample",
                "check": hashlib.sha256(b"abc").hexdigest(),
                "bytes": "3",
            }
            verify(file, record)
            file.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                verify(file, record)

    def test_steady_run_both_sides(self):
        left = Runs(np.arange(5), np.zeros((5, 2), int), np.zeros(5, int))
        right = Runs(np.arange(4, 9), np.zeros((5, 2), int), np.ones(5, int))
        matches = np.array([[0, 0, 0, 0], [50, 50, 50, 50]])
        args = (np.array([0, 4]), np.array([4, 8]), np.array([0, 9]))
        self.assertEqual(witnesses(left, right, matches, *args), {0})
        self.assertFalse(witnesses(left, right, displaced(matches), *args))


class TestQueries(unittest.TestCase):
    def test_normal_direction_and_lookup(self):
        # Two parallel sheets on the positive X side of the axis.
        xyz = np.array([[15, 0, 5], [25, 0, 5], [25, 10, 5]], float)
        normals = np.array([[-1, 0, 0], [1, 0, 0], [-1, 0, 0]], float)
        points = np.array([[20, 1, 5], [60, 0, 5], [22, 0, 5]], float)
        rows, near = measure(
            np.array([[0, 0, 0], [10, 0, 0]]), xyz, normals, np.array([4, 5, 5]), points
        )
        assert_allclose(rows, [[0, 4, 5, 5, 5], [2, 4, 5, 7, 3]])
        assert_allclose(phase(rows, 3), [4.5, np.nan, 4.7])
        assert_allclose(section(rows, 3, 2)[2], [4, 5, 14, 6])
        self.assertEqual(len(near), 4)

    def test_one_sided_and_no_points(self):
        self.assertEqual(bracket(np.array([[2, 3, 4]])).shape, (0, 5))
        self.assertEqual(bracket(np.empty((0, 3))).shape, (0, 5))

    def test_common_support_and_missing_steps(self):
        xyz = np.zeros((7, 3))
        xyz[:, 0] = np.arange(7) * 32
        values = np.array([[0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, np.nan]])
        hits, idx, distance = windows(values, xyz)
        assert_array_equal(hits, [[True], [False]])
        self.assertEqual(idx.tolist(), [2])
        self.assertEqual(distance, 32)
        xyz[3, 0] += 40
        self.assertEqual(windows(values, xyz)[1].size, 0)

    def test_slice_orientation(self):
        y, x = np.indices((5, 8))
        g = np.stack([x + 1, y + 1, x + 1], -1).astype(float)
        hits = slice_at(g, [124, 124, 0], 3.5)
        assert_allclose(hits[:, :2], hits[:, 2:] + 1)
        assert_allclose(hits[:, 2], 2.5)
        g[1, 2] = -1
        self.assertEqual(len(slice_at(g, [124, 124, 0], 3.5)), 4)


class TestPanels(unittest.TestCase):
    def test_field_ignores_incomplete_cells(self):
        g = np.full((65, 65, 3), -1.0)
        g[:2, :2] = [60.0, 70.0, 80.0]
        g[2, 2] = [500.0, 700.0, 600.0]
        ((y, x, _, ok, step, lo, hi),) = tiles(g)
        self.assertEqual((y, x, step), (0, 0, 16))
        assert_array_equal(ok, [[1, 0], [0, 0]])
        assert_array_equal(lo, [55, 65, 75])
        assert_array_equal(hi, [65, 75, 85])

    def test_field_rejects_jump(self):
        g = np.full((129, 129, 3), 20.0)
        g[1, 1, 0] += 400
        with self.assertRaisesRegex(ValueError, "Broken patch"):
            next(tiles(g))

    def test_bilinear_warp(self):
        uv = np.array([[[0, 2], [1, 4]], [[0, 1], [4, 6]]], float)
        a, b, ok = inverse(uv[..., None], np.array([[1.75, 10], [2.75, 11]]))
        self.assertTrue(ok[0])
        self.assertFalse(ok[1])
        assert_allclose([a[0], b[0]], [0.5, 0.5])
        y, x = np.indices((3, 3))
        for xx, yy, col, row in lattice(np.array([x, y]) * 8, 2, 8):
            assert_allclose(xx * 2, col)
            assert_allclose(yy * 2, row)

    def test_preserve_hole(self):
        sample = np.full((4, 4, 3), 3.0)
        sample[2, 2] = -1
        out = interpolate(sample, np.array([0.5, 1.5]), np.array([0.5, 1.5]))
        assert_allclose(out, [[3] * 3, [-1] * 3])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            archive = folder / "strips.zip"
            source = {"scan": "PHerc0139 20250728140407", "turns": 1}
            patch = Patch(2, 3, np.full((15, 20), 1000 * 8, "u2"))
            save(
                archive, Grid(0), [(patch, 3.0), (patch, 4.0)], source, multi_turn=True
            )
            summary = pack(archive, folder / "single.zip")
            self.assertEqual(summary["source_panel"], "sheet-0001")
            _, saved, _, _ = read(folder / "single.zip")
            assert_array_equal(saved.radius, patch.radius)
            view = gallery_sample(folder / "single.zip")
            q = np.frombuffer(base64.b64decode(view["points"]), "<u2").reshape(-1, 5)
            coords = q * view["scale"] + view["origin"]
            expected = saved.xyz(Grid(0)).reshape(-1, 3)
            self.assertEqual(view["name"], "PHerc0139")
            self.assertEqual(len(q), len(expected))
            assert_allclose(
                np.sort(coords[:, :3], axis=0), np.sort(expected, axis=0), atol=0.5
            )
            dst = resample(folder / "single.zip", folder, 8)
            grid = reference(folder, dst.name)
            self.assertGreater((grid[..., 2] > 0).sum(), 50)
