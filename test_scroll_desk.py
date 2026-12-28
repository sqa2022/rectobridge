"""Geometry, masking, cross-file continuity and reproducibility of the reader."""

import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np
from numcodecs import blosc

from contact import STRIDE, Contact
from faults import priority, select
from folio import source_flags
from folio_inputs import listing, verify
from radial import Grid, Patch, area_cm2
from ribbon import Kernel, extract, store, turns
from ribbon_score import Components
from transect import schedule
from turn_test import reference


class Cases(TestCase):
    def test_regularize(self):
        from contact_smooth import regularize

        a = np.full((7, 7, 3), 20.0, dtype=np.float32)
        a[2, 2] = -1
        b = a.copy()
        b[3, 3, 2] += 2
        out = regularize(a, b, a)
        self.assertEqual(out[3, 3, 2], 20.5)
        self.assertEqual(out[3, 2, 2], 20.25)
        self.assertEqual(out[2, 2, 2], -1)
        self.assertTrue(np.array_equal(regularize(a, a, a), a))
        b[2, 2] = 4
        with self.assertRaises(ValueError):
            regularize(a, b, a)

    def test_contact_counts(self):
        from scroll_report import contacts

        left = {"dist": np.array([9, 9, 12]), "nearest": np.array([0, 2, 3])}
        right = {"dist": np.array([9, 10, 4]), "nearest": np.array([2, 2, 3])}
        row = list(contacts([0, 3], left, right))[2]
        self.assertEqual((row["new"], row["lost"], row["shift_above_one"]), (1, 1, 1))

    def test_trace_settings(self):
        from atlas_sample import SCANS
        from scan_inputs import INVENTORIES
        from unroll_scan import settings

        for code in SCANS:
            key, sectors, scale, angles, dz = settings(code)
            self.assertEqual(INVENTORIES[key][0], "PHerc" + code)
            self.assertEqual(angles % sectors, 0)
            self.assertEqual(dz % (2 * scale), 0)
        with self.assertRaises(ValueError):
            settings("unknown")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.g = Grid(0, 8, 16, 30, 30)
        self.source = {"height": 8, "turns": 2, "scale": 2, "scan": "PHerc0139 123"}
        self.r = np.zeros((8, 32), np.uint16)
        self.r[1:, :16] = 80
        self.r[1:, 16:] = 160

    def test_corner_is_not_an_edge(self):
        c = Components()
        c.append(np.array([[1.0, 0], [0.0, 2]]), 0)
        c.append(np.array([[1.0, 0], [1.0, 1]]), 2)
        self.assertEqual(c.stats(2)["components"], 2)
        self.assertEqual(c.stats(2)["largest_cm2"], 5)
        self.assertEqual(c.stats(2)["longest_turns"], 1.5)

    def test_store_and_extract(self):
        path = self.folder / "s.zip"
        mask = np.zeros_like(self.r, dtype="u1")
        mask[3, 12] = 1
        store(path, self.g, self.source, self.r, mask)
        items = list(turns(path))
        np.testing.assert_array_equal(
            np.column_stack([a for _, _, a, _ in items]), self.r
        )
        self.assertEqual(items[0][3][3, 12], 1)
        extract(path, 14, 21, self.folder / "crop")
        np.testing.assert_array_equal(
            reference(self.folder, "crop"), Patch(0, 14, self.r[:, 14:21]).xyz(self.g)
        )
        with self.assertRaises(ValueError):
            extract(path, 22, 42, self.folder / "bad")

    def test_priority(self):
        q = np.stack(np.mgrid[1:11, 1:11], -1).astype("f4")
        q = np.dstack((q, np.ones((10, 10), "f4")))
        self.assertEqual(priority(q, 1).max(), 0)
        q[:, 5:, 2] += 3
        q[1, 2] = -1
        flag = select(priority(q, 1), q[..., 2] > 0, 10)
        self.assertEqual(flag.sum(), 10)
        self.assertFalse(flag[1, 2])
        self.assertTrue(flag[:, 4:6].any())
        self.assertFalse(select(np.ones((2, 2)), np.ones((2, 2), bool), 0).any())

    def test_source_bits(self):
        m = np.array([[1, 2], [3, 4]], np.uint8)
        q = np.ones((2, 2, 3))
        g = np.array([[0, 1], [2, 0]], np.uint8)
        flags = source_flags(m, q, g, 1, "PHerc0332")
        np.testing.assert_array_equal(flags, [[65, 80], [96, 72]])

    def test_spacing(self):
        a = [(80, 0.99, 1, 4, 1), (50, 0.95, 2, 3, 7), (150, 0.72, 3, 5, 1)]
        self.assertEqual(list(schedule(a, 10, 3, 45)), [(3, 5, 1), (1, 4, 1)])

    def test_inputs(self):
        x = [
            "ink/PHerc0139_t001.jpg",
            "../ink/PHerc0139_t001.jpg",
            "second_layers/PHerc0139_t006b/x.tif",
            "ink/test.jpg",
        ]
        tree = [{"type": "blob", "path": v} for v in x]
        self.assertEqual([v["path"] for v in listing("PHerc0139", tree)], [x[0], x[2]])
        with self.assertRaises(ValueError):
            verify(b"x", {"size": 1, "sha": "0", "path": "a"})

    @skipUnless(os.getenv("RIBBON_LIB"), "Set RIBBON_LIB")
    def test_area(self):
        k = Kernel(Path(os.environ["RIBBON_LIB"]))
        random = np.random.default_rng(9)
        self.r[1:] += random.integers(0, 20, self.r[1:].shape, dtype=np.uint16)
        self.r[5, 8] = 0
        self.assertAlmostEqual(
            k.areas(self.r, self.g).sum(),
            area_cm2(Patch(0, 0, self.r).xyz(self.g), self.g.voxel_um),
            places=7,
        )

    @skipUnless(os.getenv("RIBBON_LIB"), "Set RIBBON_LIB")
    def test_mend(self):
        k = Kernel(Path(os.environ["RIBBON_LIB"]))
        volume = (32, 32, 32)
        (self.folder / "grid.json").write_text(
            json.dumps({"grid": vars(self.g), "source": self.source, "shape": volume})
        )
        original = self.r.copy()
        original[:, 6:8] = 0
        for fill in (0, 255):
            data = original.copy()
            b = np.full((8, 32, 4), fill, "u1")
            (self.folder / "0").write_bytes(
                blosc.compress(b, typesize=1, clevel=1, shuffle=0, cname=b"lz4")
            )
            p = k.repair(data, self.g, self.source, volume, self.folder)
            self.assertEqual(bool(p.any()), bool(fill))
            self.assertTrue((data[p > 0] == 80).all())
            np.testing.assert_array_equal(data[original > 0], original[original > 0])
        with self.assertRaises(ValueError):
            k.repair(data[:, ::-1], self.g, self.source, volume, self.folder)

    @skipUnless(os.getenv("CONTACT_LIB"), "Set CONTACT_LIB")
    def test_wall(self):
        from contact import SHAPE

        idx = np.full(tuple((i + 191) // 192 for i in SHAPE), -1, "i4")
        idx[0, 0, 0] = 0
        np.save(self.folder / "lookup.npy", idx)
        y, x = np.mgrid[0:9, 0:9]
        q = np.stack([8 * x + 20, 8 * y + 20, np.full_like(x, 119)], -1).astype("f4")
        for layers, move in (([], False), ([60], True), ([60, 62], False)):
            b = np.zeros((192, 192, 24), "u1")
            b[layers] = 255
            self.assertEqual(b.nbytes, STRIDE)
            b.tofile(self.folder / "paper.bin")
            fit = Contact(self.folder, Path(os.environ["CONTACT_LIB"])).fit(q)
            np.testing.assert_array_equal(fit[0], q[0])
            self.assertAlmostEqual(fit[4, 4, 2], 119.75 if move else 119)
