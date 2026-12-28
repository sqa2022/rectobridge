"""Synthetic joins, held edge protocol and read-back tests for the four shipped pairs."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from join import Mismatch, attach, extend, join, unique
from mates import correspond, samples, shortlist
from registration import Chart, OffsetChart, supported
from repair import read_mesh, write_mesh
from seam_samples import SITES
from seam_test import ROOT, inputs, tail, visible


def sheet():
    y, x = np.mgrid[0:96, 0:180].astype("f4")
    return np.stack([3 + 2 * x, 1 + 2 * y, 100 + 0.0001 * x**2], axis=-1)


class Seam(unittest.TestCase):
    def test_rigid(self):
        y, x = np.mgrid[2:128:3, 2:104:3].reshape(2, -1)
        src = np.column_stack([y, x])
        target = src[:, ::-1] * [-1, 1] + [211, 59]
        chart = Chart(src, target, (128, 104))
        np.testing.assert_allclose(chart(src), target, atol=1e-8)
        np.testing.assert_allclose(
            chart(np.array([[0, 0], [127, 103]])), [[211, 59], [108, 186]], atol=1e-8
        )
        self.assertRaises(ValueError, chart, np.array([[128, 1]]))
        self.assertFalse(supported(np.repeat(src[[0]], 500, axis=0)))

    def test_match(self):
        grid = sheet()
        a, b = grid[:, :130].copy(), grid[:, 56:].copy()
        matches = list(shortlist([samples(g, 5) for g in [a, b, b + [0, 0, 20]]]))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][:2], (0, 1))
        for donor in [b, b[:, ::-1], b.transpose(1, 0, 2)]:
            out, added, offset, step = extend(a, donor, correspond(a, donor))
            self.assertEqual(step, 12)
            self.assertEqual(added.sum(), 50 * 96)
            np.testing.assert_array_equal(offset, [0, 0])
            np.testing.assert_allclose(out, grid, atol=1e-4)
        np.testing.assert_array_equal(grid[:, :130], a)

    def test_staggered_maps_accept_reflections_and_reject_invalid_points(self):
        grid = sheet()
        a, b = grid[:, :130], grid[:, 56:][:, ::-1]
        c = correspond(a, b)
        fit = OffsetChart(c[:, :2].astype(float), c[:, 2:4].astype(float), b.shape[:2])
        self.assertLess(np.linalg.det(fit.rotation), 0)
        self.assertRaises(ValueError, fit, np.array([[1, -1]]))
        for mode in ({"offset_grid": True}, {"collar": True}):
            out, added, offset, step = extend(a, b, c, **mode)
            self.assertEqual(step, 6)
            self.assertEqual(added.sum(), 50 * 96)
            np.testing.assert_array_equal(offset, [0, 0])
            np.testing.assert_array_equal(out[:, :130], a)
            np.testing.assert_allclose(out, grid, atol=1e-4)

    def test_collar_requires_directly_measured_contact(self):
        grid = sheet()
        a = grid[:, :130]
        coords = np.argwhere(grid[:, :, 2] > 0)
        values = grid.copy()
        values[:, 20:45, 2] += 4

        def attempt(**options):
            return attach(
                a, grid.shape[:2], coords, values[tuple(coords.T)], 6, **options
            )

        self.assertRaises(Mismatch, attempt)
        _, extra, _, _ = attempt(collar=True)
        # Corner pixels have only six supporting hits in the 5 by 5 window.
        self.assertFalse(extra[[0, -1], 130].any())
        self.assertEqual(extra.sum(), 96 * 50 - 2)
        # No support two cells behind the new seam, though the edge still fits.
        values[:, 128, 2] += 3
        self.assertRaisesRegex(ValueError, "No connected", attempt, collar=True)
        values[:, :100, 2] += 5
        self.assertRaises(Mismatch, attempt, collar=True)

    def test_preserve_hole(self):
        grid = sheet()
        a, b = grid[:, :130].copy(), grid[:, 56:].copy()
        a[27:30, 80:83] = -1
        out, added, _, _ = extend(a, b, correspond(a, b))
        self.assertTrue((out[27:30, 80:83] == -1).all())
        self.assertFalse(added[:, :130].any())

    def test_reject(self):
        grid = sheet()
        a, b = grid[:, :130].copy(), grid[:, 56:].copy()
        c = correspond(a, b)
        b[:, :, 2] += 4
        self.assertEqual(len(correspond(a, b)), 0)
        self.assertRaisesRegex(ValueError, "wider", extend, a, b, correspond(a, b))
        self.assertRaisesRegex(ValueError, "Disagreement", extend, a, b, c)
        self.assertRaisesRegex(
            ValueError, "No connected", extend, a, a, correspond(a, a)
        )

    def test_fold(self):
        coords = np.array([[1, 3], [0, 6], [1, 3], [2, 4], [2, 4]])
        xyz = np.array([[4, 6, 7], [5, 6, 7], [4, 6, 7], [7, 8, 9], [7, 8, 15]], float)
        q, v = unique(coords, xyz)
        np.testing.assert_array_equal(q, [[0, 6], [1, 3]])
        np.testing.assert_array_equal(v, xyz[[1, 0]])

    def test_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_mesh(root / "a", sheet(), {"volume_id": "V1"})
            write_mesh(root / "b", sheet(), {"volume_id": "V2"})
            self.assertRaisesRegex(
                ValueError, "Incompatible", join, root / "a", root / "b", root / "other"
            )
            self.assertFalse((root / "other").exists())

    def test_sites(self):
        with (
            ZipFile(ROOT / "seam-examples.zip") as f,
            tempfile.TemporaryDirectory() as d,
        ):
            self.assertIsNone(f.testzip())
            allowed = {"donor.png", "join.json", "x.tif", "y.tif", "z.tif", "meta.json"}
            for key in SITES:
                folder = Path(d) / str(key)
                for sub in ["base.tifxyz", "donor.tifxyz", "joined.tifxyz"]:
                    src = folder / sub
                    src.mkdir(parents=True)
                    for file in allowed:
                        name = f"{key}/{sub}/{file}"
                        if name in f.namelist():
                            (src / file).write_bytes(f.read(name))
                a, _ = read_mesh(folder / "base.tifxyz")
                b, _ = read_mesh(folder / "donor.tifxyz")
                target = folder / "joined.tifxyz"
                ref, _ = read_mesh(target)
                grid, m, offset, _ = extend(a, b, correspond(a, b))
                np.testing.assert_allclose(ref, grid, atol=1e-4, rtol=0)
                data = json.loads((target / "join.json").read_text())
                self.assertEqual(offset.tolist(), data["origin_rc"])
                np.testing.assert_array_equal(
                    m, np.array(Image.open(target / "donor.png")) > 0
                )
                self.assertEqual(int(m.sum()), data["donor_vertices"])

    def test_held_collar_distance_in_original_frame(self):
        from collar_test import reserve

        grid = sheet()
        added = np.zeros(grid.shape[:2], bool)
        added[:, 130:] = True
        coords = np.array([[15, 110], [15, 113], [15, 119]])
        hold = reserve(grid, added, np.array([10, 10]), coords)
        np.testing.assert_array_equal(hold, [False, True, True])

    def test_offset_reports_and_fixed_masks(self):
        def rows(label):
            with (ROOT / f"seam-{label}.csv").open() as f:
                return list(csv.DictReader(f))

        strict = rows("offset-audit")
        collar = rows("collar-audit")
        self.assertEqual(len(strict), 434)
        self.assertEqual(len(collar), 434)
        self.assertEqual(sum(a["result"] == "candidate" for a in strict), 295)
        for a, b in zip(strict, collar, strict=True):
            self.assertEqual(a["pair"], b["pair"])
            if a["result"] == "candidate":
                self.assertEqual(a, b)
            if b["result"] == "candidate":
                self.assertTrue(1 <= float(b["low"]) <= float(b["high"]) <= 3)
        tested = rows("collar-test")
        self.assertEqual(len(tested), 2 * 404)
        self.assertEqual(sum(bool(a["mean"]) for a in tested), 2 * 396)
        for a, b in zip(tested[::2], tested[1::2], strict=True):
            for k in ("pair", "seen", "hidden"):
                self.assertEqual(a[k], b[k])
        fixed = {
            (a["pair"], a["split"]): a["hidden"]
            for a in rows("scores")
            if a["method"] == "lattice"
        }
        changed = rows("offset")
        self.assertEqual(len(changed), len(fixed) * 2)
        for a in changed:
            self.assertEqual(fixed[a["pair"], a["split"]], a["hidden"])

    def test_completeness(self):
        study = list(inputs(ROOT / "seam-pairs.csv", ROOT / "seam-contacts.npz"))
        self.assertEqual(len(study), 434)
        self.assertEqual(sum(len(c) for _, _, c, _ in study), 1092704)
        with (ROOT / "seam-scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(study) * 10)
        counts = {
            (int(r["pair"]), r["split"], r["method"]): int(r["hidden"]) for r in rows
        }
        for i, r, c, d in study:
            forward = visible(c[:, :2], d[1])
            reverse = tail(c[:, 2:4], r["a"] + " " + r["b"])
            for k in ["rigid", "affine", "spline8", "spline12", "lattice"]:
                self.assertEqual(counts[i, "forward", k], int((~forward).sum()))
                self.assertEqual(counts[i, "reverse", k], int((~reverse).sum()))
        with (ROOT / "seam-audit.csv").open() as f:
            joins = list(csv.DictReader(f))
        self.assertEqual([int(r["pair"]) for r in joins], [i for i, *_ in study])
        ready = [r for r in joins if r["result"] == "candidate"]
        self.assertEqual(len(ready), 282)
        self.assertTrue(
            all(1 <= float(r["low"]) <= float(r["high"]) <= 3 for r in ready)
        )
