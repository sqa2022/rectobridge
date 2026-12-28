"""Small whole-scan fixtures. No download, credentials or source data required."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numcodecs import blosc

from atlas_uv import coordinates
from full_scan import HALO, crop, inputs, sectors
from helix_flat import distortions, monotone
from meridians import audit, bounded, cuts
from radial import Grid, Patch, area_cm2, save, sheets
from scan_inputs import index
from spiral_scan import assemble, panels, pieces, raster
from sweep_order import register, samples


def sheet(g, start, r=100, w=24, h=64):
    p = Patch(0, start, np.full((h, w), r * 8, "u2"))
    return g, {"cm2": area_cm2(p.xyz(g), g.voxel_um), "vertices": h * w}, p


class Order(unittest.TestCase):
    def setUp(self):
        self.g = Grid(4, 8, 96, 0, 0, 8.6)

    def test_inventory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            key = root / "0_0_0"
            key.write_bytes(b"x")
            path.write_text(
                json.dumps(
                    {"0/0/0": [1, hashlib.md5(b"x", usedforsecurity=False).hexdigest()]}
                )
            )
            self.assertEqual(len(inputs(root, path, (192, 192, 192))), 1)
            with self.assertRaises(ValueError):
                index("139", path, False)
            key.write_bytes(b"y")
            with self.assertRaises(ValueError):
                inputs(root, path, (192, 192, 192))

    def test_spool_halos_wrap(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            a = np.arange(192, dtype="u1")[None, :, None]
            self.assertEqual(sectors([a], 4, work), 1)

            def unpack(name):
                return np.frombuffer(blosc.decompress((work / name).read_bytes()), "u1")

            np.testing.assert_array_equal(
                unpack("0-0.bin")[: 2 * HALO], np.arange(192 - 2 * HALO, 192)
            )
            np.testing.assert_array_equal(
                unpack("3-0.bin")[-2 * HALO :], np.arange(2 * HALO)
            )

    def test_cut_excludes_halo(self):
        p = sheet(self.g, 0, w=24 + 2 * HALO)[2]
        [(q, value)] = list(crop(p, self.g, 48, 24, 0))
        self.assertEqual((q.column, q.radius.shape[1]), (48, 24))
        self.assertAlmostEqual(value, sheet(self.g, 48)[1]["cm2"])

    def test_seams(self):
        items = [sheet(self.g, t * 24, r) for r in [100, 120] for t in range(4)]
        joins = list(cuts(items, 4))
        self.assertEqual(len(joins), 8)
        self.assertTrue(all(u.key // 4 == v.key // 4 for u, v, _ in joins))
        self.assertEqual(sum(s["matched"] for s in audit(items, 4)), 8)
        self.assertEqual(list(bounded(items, [[1, 2, 3]], 4)), [[1, 2, 3]])

    def test_no_turn_label_from_absolute_position(self):
        items = [sheet(self.g, 0, r) for r in [160, 120, 100, 140]]
        np.testing.assert_array_equal(register(items), [3, 1, 0, 2])

    def test_origin(self):
        item = sheet(self.g, 84, 100, w=24)
        loc, _, ids = samples([item])
        self.assertTrue((ids[loc % 96 < 12] == 1).all())
        self.assertTrue((ids[loc % 96 >= 84] == 0).all())
        r, owner = raster([item], [1], 2, 12, 3)
        self.assertEqual(int((owner != 0).sum()), 10 * 24)
        self.assertTrue((r[:, 180:204] == 800).all())

    def test_repeated_slots(self):
        items = [sheet(self.g, 0, r) for r in [110, 111, 112]]
        r, owner = raster(items, [0, 0, -1], 0, 2, 1)
        self.assertTrue((owner[:, :24] == 1).all())
        self.assertTrue((r[:, :24] == 880).all())

    def test_flat_on_a_cylinder(self):
        p = sheet(self.g, 0, w=32)[2]
        uv, margin, used = coordinates(p, self.g)
        self.assertTrue(used)
        self.assertGreater(margin, 0)
        self.assertGreater(monotone(uv), 0)
        a, b = distortions(p, uv, 8, self.g)
        self.assertGreater(np.median(a), 0.15)
        self.assertLess(np.max(b), 0.001)

    @unittest.skipUnless(os.getenv("HELIX_LIB"), "Compile helix.cpp before running")
    def test_panel_seam_counts_each_face_once(self):
        from helix import Kernel

        g = Grid(4, 8, 96, 0, 0, 9.362)
        item = sheet(g, 84, 512, w=32)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = assemble(
                [item], [0], 2, Kernel(os.environ["HELIX_LIB"]), root, rows=9
            )
            self.assertEqual(report["retained"], 32 * 64)
            results = list(pieces(g, panels(root, report, span=1)))
            self.assertEqual(len(results), 2)
            self.assertAlmostEqual(sum(a for _, a in results), item[1]["cm2"], places=5)
            save(root / "out.zip", g, results, {}, multi_turn=True)
            self.assertEqual(len(list(sheets(root / "out.zip", allow_strips=True))), 2)


if __name__ == "__main__":
    unittest.main()
