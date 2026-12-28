"""Offline regression checks for CT sampling, seed handling and evaluation membership."""

import csv
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from march import load
from point_cases import ROOT, Crops, cases
from point_compare import Tracer, packed
from point_pack import build, local

HERE = Path(__file__).resolve().parent


class PointStudy(unittest.TestCase):
    def test_membership(self):
        sizes = {}
        ids = set()
        for row, grid in cases():
            sizes[row["scroll"]] = sizes.get(row["scroll"], 0) + 1
            self.assertEqual(grid.shape, (48, 112, 3))
            self.assertTrue(np.all(grid >= 0))
            ids.add(row["id"])
        self.assertEqual(len(ids), 80)
        self.assertEqual(list(sizes.values()), [10] * 8)
        with (ROOT / "point-trials.csv").open() as f:
            standard = list(csv.DictReader(f))
        with (ROOT / "point-snap.csv").open() as f:
            snaps = list(csv.DictReader(f))
        for records, methods in [(standard, ("settled", "rings")), (snaps, ("snap",))]:
            for offset in ("-2", "0", "2"):
                for method in methods:
                    rows = [
                        r
                        for r in records
                        if r["offset"] == offset and r["method"] == method
                    ]
                    self.assertEqual(len(rows), 80)
                    self.assertEqual({r["id"] for r in rows}, ids)
                    self.assertEqual(sum(float(r["available"]) == 1 for r in rows), 69)
        self.assertEqual(len(Crops(Path()).expected), 581)

    def test_local_export(self):
        import zarr

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "small.zarr"
            a = zarr.open(
                str(source),
                mode="w",
                shape=(145, 155, 165),
                chunks=(64, 64, 64),
                dtype="u1",
            )
            a[75, 74, 73] = 221
            item = local(source, [73, 74, 75])
            self.assertEqual(item["origin"], [9, 10, 11])
            import base64

            self.assertEqual(base64.b64decode(item["data"])[129**3 // 2], 221)
            self.assertRaises(ValueError, local, source, [40, 70, 70])
            item["source"] = "</script>"
            html = folder / "report.html"
            build([item], html)
            text = html.read_text("utf-8")
            self.assertEqual(text.count("</script>"), 1)
            self.assertNotIn(str(folder), text)
            self.assertNotIn("__CASES__", text)
            self.assertRaises(FileExistsError, build, [item], html)

    def test_offline_chunks(self):
        row, grid = next(cases())
        origin = np.rint(grid[24, 56]).astype(int) - 64
        with tempfile.TemporaryDirectory() as folder:
            store = Crops(Path(folder))
            self.assertRaises(FileNotFoundError, store.read, row, origin)
            store.expected.clear()
            cube, mask = store.read(row, origin)
            self.assertFalse(mask.any())
            self.assertFalse(cube.any())


@unittest.skipUnless(
    shutil.which("node"), "Node.js is required to run the browser solver"
)
class PointSolver(unittest.TestCase):
    def test_numeric_conventions(self):
        script = """
        const assert=require('node:assert/strict'),p=require('./point_trace.js');
        const bytes=Uint8Array.from({length:24},(_,i)=>i);
        const v=p.volume(bytes,[2,3,4]);
        assert.equal(v.at(.5,1,1.5),11.5);
        assert.equal(v.at(27,3,4),23);
        assert.throws(()=>p.volume(bytes,[3,3,3]),/dimensions/);
        const zero=p.volume(new Uint8Array(65**3),[65,65,65]);
        assert.throws(()=>p.trace(zero,[32,32,32],[]),/contrast/);
        assert.throws(()=>p.trace(zero,[2,32,32],[]),/inside/);
        assert.throws(()=>p.trace(zero,[32,32,32],[],12),/rings/);
        """
        subprocess.run(["node", "-e", script], cwd=HERE, check=True)

    def test_reference_plane(self):
        z = np.arange(129)
        block = np.broadcast_to(
            (20 + 145 * np.exp(-0.1 * (z - 64) ** 2)).astype("u1")[:, None, None],
            (129,) * 3,
        )
        p = np.array([64.3, 63.9, 64.0])
        weights = load()
        self.assertEqual(len(packed(weights)), 37763 * 4)
        self.assertEqual(len(packed(load(HERE / "point.npz"))), 50401 * 4)
        with Tracer(weights) as tracer:
            mesh, _, strength = tracer.trace(block, p)
            self.assertGreater(strength, 0.99)
            np.testing.assert_array_equal(mesh[20, 20], p)
            self.assertLess(np.max(np.abs(mesh[:, :, 2] - 64)), 0.01)
            self.assertTrue(
                np.allclose(np.linalg.norm(np.diff(mesh, axis=1), axis=2), 2, atol=0.01)
            )
        with Tracer(weights, snap=True) as tracer:
            point = p + [0, 0, 2]
            mesh, _, _ = tracer.trace(block, point)
            self.assertTrue(np.isfinite(mesh).all())
            self.assertLessEqual(np.linalg.norm(mesh[20, 20] - point), 2.50001)
            np.testing.assert_allclose(mesh[20, 20, :2], point[:2])
