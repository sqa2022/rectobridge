import csv
import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

from box_trace import extend
from radial import Kernels
from slab import Sheet, export, save, section, sheets, unwrap
from slab_score import intersection
from survey import ROOT, checksums, jobs


class GridTests(unittest.TestCase):
    def test_rays_at_both_scales(self):
        v = np.random.default_rng(92).integers(2, size=(20, 24, 32), dtype="u1")
        for a in (0, 1):
            for s in (2, 4):
                u = v.swapaxes(1, 2) if a else v
                expected = np.repeat(u[:: 4 // s, :: 4 // s], s, axis=-1)
                np.testing.assert_array_equal(
                    np.unpackbits(section(v, a, s), axis=-1), expected
                )

    def test_reject_misaligned(self):
        with self.assertRaises(ValueError):
            section(np.zeros((33, 36, 32)), 0, 2)

    def test_round_trip_and_largest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = Sheet(0, 3, 2, np.array([[12.0, 0, 13], [5, 6.25, 10]], "f"), 0.1)
            b = Sheet(1, 4, 8, np.array([[50.0, 48.75], [50, 51]], "f"), 0.5)
            p = root / "boxes.zip"
            save(p, [20, 30, 40], [a, b], {"scan": "test"})
            got = list(sheets(p))
            np.testing.assert_array_equal(got[0][2].depth, a.depth)
            np.testing.assert_array_equal(got[0][2].xyz(got[0][0])[0, 1], [-1, -1, -1])
            np.testing.assert_array_equal(got[1][2].xyz(got[1][0])[0, 0], [104, 80, 52])
            export(p, root / "selected", 1)
            paths = list((root / "selected").iterdir())
            self.assertEqual([f.name for f in paths], ["sheet-0001.tifxyz"])
            self.assertAlmostEqual(tifffile.imread(paths[0] / "y.tif")[0, 1], 78.75)
            with self.assertRaises(ValueError):
                export(p, root / "empty", 0)
            self.assertFalse((root / "empty").exists())

    def test_truncated_archive(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "sheet.zip"
            with ZipFile(p, "w") as z:
                z.writestr("sheet-0000.bin", b"0")
                z.writestr(
                    "index.json",
                    json.dumps(
                        {
                            "origin_zyx": [0, 0, 0],
                            "format": "rectobridge-slab-1",
                            "step": 8,
                            "sheets": [
                                {
                                    "shape": [10, 10],
                                    "row": 0,
                                    "column": 0,
                                    "axis": 0,
                                    "id": "sheet-0000",
                                }
                            ],
                        }
                    ),
                )
            with self.assertRaisesRegex(ValueError, "depth stream"):
                list(sheets(p))

    def test_extension_needs_support_and_stays_inside(self):
        v = np.zeros((48, 48, 48), "u1")
        base = Sheet(0, 1, 1, np.full((10, 10), 96.0, "f"), 1)
        self.assertEqual(
            sum(np.count_nonzero(p.depth) for p in extend(base, v, 9.0, 0)), 100
        )
        v[:, :, 47] = 1
        extra = extend(base, v, 9.0, 0)[0]
        new = extra.depth[(extra.depth > 0) & (extra.depth != 96)]
        self.assertGreater(len(new), 0)
        self.assertLessEqual(new.max(), 95)
        self.assertLessEqual(extra.row + len(extra.depth), 12)

    def test_valid_base_near_volume_edge(self):
        v = np.zeros((40, 48, 48), "u1")
        v[:, 46, :] = 1
        s = Sheet(1, 0, 1, np.full((10, 10), 92.0, "f"), 1)
        p = extend(s, v, 9.0, 0)[0]
        self.assertEqual(p.depth.shape, (10, 12))
        self.assertTrue((p.depth > 0).all())

    def test_foreground_does_not_bridge_a_hole(self):
        d = np.full((6, 6), 40.0, "f")
        d[3, 3] = 0
        s = Sheet(0, 0, 0, d, 1)
        q = np.array([[41, 3, 3], [40, 21, 21], [40, 3, 3], [50, 3, 3]], float)
        n = np.eye(3)[[0, 0, 1, 0]]
        k, e = intersection(s, q, n)
        np.testing.assert_array_equal(k, [0])
        np.testing.assert_array_equal(e, [1])

    @unittest.skipUnless(os.environ.get("RADIAL_LIB"), "compile radial.cpp")
    def test_parallel_paper(self):
        v = np.zeros((64, 64, 64), "u1")
        v[:, :, 12:14] = 1
        v[:, :, 32:34] = 1
        p = list(unwrap(v, 9.362, Kernels(os.environ["RADIAL_LIB"]), 0.01))
        self.assertEqual(len(p), 2)
        self.assertTrue(all(s.axis == 0 for s in p))
        np.testing.assert_allclose(
            sorted(np.median(s.depth) for s in p), [50, 130], atol=0.25
        )


class Release(unittest.TestCase):
    def test_all_source_keys(self):
        entries = json.loads((ROOT / "survey-boxes.json").read_bytes())
        keys = {k for r in entries for _, _, k in jobs(r, Path("."))}
        self.assertEqual(keys, set(checksums(ROOT / "survey-blocks.csv")))
        self.assertEqual(len(keys), 26 * 48)
        with (ROOT / "direct-cases.csv").open() as f:
            direct = {
                (
                    r["scroll"],
                    "_".join(
                        str(int(r[a]) + d) for a, d in zip("zyx", idx, strict=True)
                    ),
                )
                for r in csv.DictReader(f)
                for idx in np.ndindex((int(r["k"]),) * 3)
            }
        with (ROOT / "direct-blocks.csv").open() as f:
            self.assertEqual(
                direct, {(r["scroll"], r["block"]) for r in csv.DictReader(f)}
            )
        self.assertEqual(len(direct), 318)

    def test_tables(self):
        with (ROOT / "survey-results.csv").open() as f:
            rows = {r["scroll"]: r for r in csv.DictReader(f)}
        with (ROOT / "downloads.csv").open() as f:
            files = list(csv.DictReader(f))
        self.assertEqual(len(files), 31)
        for r in files:
            if r["file"].startswith("b"):
                continue
            t = rows[Path(r["file"]).stem]
            for k in ["vertices", "charts"]:
                self.assertEqual(r[k], t[k])
            self.assertAlmostEqual(float(r["cm2"]), float(t["cm2"]), 5)
        self.assertEqual(sum(int(r["n"]) for r in rows.values()), 1022448)

    def test_no_training_scroll_in_test(self):
        splits = {}
        with (ROOT / "cube-location.csv").open() as f:
            for r in csv.DictReader(f):
                self.assertEqual(splits.setdefault(r["scroll"], r["split"]), r["split"])
        self.assertEqual(len(splits), 28)
        self.assertEqual(list(splits.values()).count("test"), 8)


@unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
class CTTests(unittest.TestCase):
    def test_tiling_is_complete(self):
        from read_volume import tiles

        v = np.zeros((75, 165, 169), "u1")
        for box, crop, dest in tiles(v.shape):
            v[box][crop] += 1
            self.assertEqual(v[box][crop].shape, v[dest].shape)
        self.assertTrue(np.all(v == 1))

    def test_matches_whole_prediction(self):
        import torch

        from read_volume import likelihood
        from tissue import load, predict, prepare

        torch.set_num_threads(2)
        model = load(ROOT / "tissue.npz")
        v = np.random.default_rng(2).integers(256, size=(160, 32, 32), dtype="u1")
        np.testing.assert_allclose(
            likelihood(model, v), predict(model, prepare(v)), atol=2e-6
        )
