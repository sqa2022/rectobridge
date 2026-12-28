"""Path evidence, face connectivity and multi-turn read-back."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from edge_guard import accept, prune, seam
from radial import Grid, Patch, export, save, sheets


class Guard(unittest.TestCase):
    def test_center_support_absence_and_competing_radii(self):
        v = np.zeros((3, 5, 11), "i1")
        v[0, :, :9] = 1
        v[0, 1, 8] = 0
        v[1, 2, 0] = -1
        v[2, 3] = 1
        v[1, 4, :8] = 1
        seen, passed = accept(v)
        np.testing.assert_array_equal(seen, [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(passed, [1, 0, 0, 0, 1])
        self.assertRaises(ValueError, accept, v[:, :, :8])

    def test_suppress_both_directions_and_disconnected_faces(self):
        for k in range(4):
            r = np.full((10, 20), 8800, "u2")
            r[:, :8] = 8780
            # Faces left after pruning remain behind the trusted side of the seam.
            a = np.rot90(r[:, :8], k)
            b = np.rot90(r, k)
            y, x = np.argwhere(b == 8780).min(0)
            base, full = Patch(y, x, a), Patch(0, 0, b)
            ids = seam(base, full)
            self.assertEqual(ids.shape, (2, 10))
            q, keep = prune(base, full, ids, np.ones(10, bool))
            np.testing.assert_array_equal(q.radius, b)
            self.assertTrue(keep.all())
            q, keep = prune(base, full, ids, np.zeros(10, bool))
            np.testing.assert_array_equal(q.radius, a)
            self.assertFalse(keep.any())
            q, keep = prune(base, full, ids, np.arange(10) < 5)
            self.assertEqual(int(keep.sum()), 5)
            self.assertEqual(seam(base, q).shape, (2, 5))

    def test_long_grid_keeps_angular_pitch_on_export(self):
        grid = Grid(0, 12, 48)
        strip = Patch(22, 12, np.full((9, 123), 9000, "u2"))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "long.zip"
            save(path, grid, [(strip, 0)], {}, multi_turn=True)
            with self.assertRaises(ValueError):
                list(sheets(path))
            ((read_grid, _, item),) = sheets(path, allow_strips=True)
            self.assertEqual(read_grid, grid)
            np.testing.assert_array_equal(item.radius, strip.radius)
            dest = Path(root) / "mesh"
            export(path, dest)
            folder = dest / "sheet-0000.tifxyz"
            meta = json.loads((folder / "meta.json").read_text())
            np.testing.assert_allclose(meta["scale"], [1 / 12, 1 / 12])
            xyz = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], -1)
            np.testing.assert_allclose(xyz, strip.xyz(grid))
            np.testing.assert_allclose(xyz[:, 0], xyz[:, 48])
            single = Path(root) / "single.zip"
            save(single, grid, [(strip, 0)], {})
            with self.assertRaises(ValueError):
                list(sheets(single, allow_strips=True))
