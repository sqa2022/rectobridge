"""Offline registration, cycle, provenance and real archive checks."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from assemble import discover, run, solve
from assembly import Contact, Layout
from radial import Grid, Patch
from repair import write_mesh
from roll import agreement, matches, merge, paths, rims
from seam_test import ROOT


def patches():
    i, j = np.mgrid[0:96, 0:192].astype("f")
    g = np.stack([200 + 2 * j, 100 + 2 * i, 400 + 0.0001 * j**2], -1)
    return g, {"a": g[:, :132], "b": g[:, 30:162], "c": g[:, 60:][:, ::-1]}


class GroupTest(unittest.TestCase):
    def test_reversal_and_preservation(self):
        ref, grids = patches()
        edges = discover(grids)
        self.assertEqual(len(edges), 3)
        result, owner, info = solve(grids, edges, root="b")
        self.assertEqual(info["checks"]["used"], 3)
        self.assertEqual(info["origin_rc"], [0, 30])
        np.testing.assert_array_equal(result[:, 30:162], grids["b"])
        np.testing.assert_allclose(result, ref, atol=0.0001)
        self.assertEqual(set(np.unique(owner)), {1, 2, 3})

    def test_reject_conflicting_loop(self):
        _ref, grids = patches()
        shapes = {k: v.shape[:2] for k, v in grids.items()}
        edges = discover(grids)
        bad = next(e for e in edges if e.a == "a" and e.b == "c")
        for shift in (False, True):
            c = bad.xy[::2].copy()
            if shift:
                c[:, 3] -= 22
            else:
                c[:, 2] = 95 - c[:, 2]
            altered = [Contact(e.a, e.b, c) if e is bad else e for e in edges]
            layout = Layout(shapes, altered, "b").fit()
            self.assertEqual(len(layout.ignored), 1)
            self.assertTrue(all(layout.errors(e).max() < 1.0e-3 for e in layout.links))
        self.assertRaisesRegex(ValueError, "Disconnected", Layout, shapes, edges[:1])

    def test_separate_scans_and_disconnected_inputs(self):
        _, g = patches()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_mesh(path / "a", g["a"], {"volume_id": "a"})
            write_mesh(path / "b", g["b"], {"volume_id": "b"})
            self.assertRaisesRegex(
                ValueError, "Incompatible", run, [path / "a", path / "b"], path / "out"
            )
            write_mesh(path / "c", g["c"] + [0, 0, 80])
            report = run([path / "c", path / "a"], path / "other")
            self.assertEqual(report["isolated"], ["a", "c"])
            self.assertFalse(report["groups"])

    def test_no_support(self):
        # Simulate an overlap whose two 3D surfaces are truly separated.
        _, grids = patches()
        contacts = discover(grids)
        grids["a"] = grids["a"] + [0, 0, 50]
        grids["c"] = grids["c"] + [0, 0, 90]
        result, _, info = solve(grids, contacts, root="b", local=True)
        self.assertEqual(info["checks"]["used"], 1)
        np.testing.assert_array_equal(result, grids["b"])

    def test_published_example(self):
        with ZipFile(ROOT / "assembly-examples.zip") as z:
            self.assertIsNone(z.testzip())
            for n in (1, 14, 34, 38):
                p = json.loads(z.read(f"{n}/output/report.json"))
                summary = p["groups"][0]["checks"]
                self.assertGreater(summary["vertices"], summary["largest"])
                self.assertGreaterEqual(summary["low"], 1.0)
                self.assertLessEqual(summary["high"], 3.0)
                self.assertEqual(summary["used"], 4 if n == 38 else 5)

    def test_completeness(self):
        with (ROOT / "assembly-audit.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 47)
        self.assertEqual(sum(int(r["nodes"]) for r in rows), 180)
        self.assertEqual(sum(int(r["used"]) for r in rows), 158)
        self.assertTrue(all(int(r["vertices"]) > int(r["largest"]) for r in rows))
        with (ROOT / "assembly-scores.csv").open() as f:
            study = list(csv.DictReader(f))
        self.assertEqual(len(study), 4 * len(rows))
        self.assertEqual(
            sum(int(r["hidden"]) for r in study if r["method"] == "global"), 131754
        )


class CutTest(unittest.TestCase):
    def test_cut(self):
        g = Grid(100, angles=32)

        def part(col, r):
            return (g, {}, Patch(0, col, np.full((60, 10), 8 * r, "u2")))

        items = [part(22, 30), part(0, 31), part(0, 62), part(22, 64)]
        links = list(matches(*rims(items, 0)))
        self.assertEqual(list(paths(links)), [[0, 1], [3, 2]])
        patches = list(merge(items, [0, 1]))
        self.assertEqual(len(patches), 1)
        p, _ids = patches[0]
        self.assertEqual(p.radius.shape, (60, 20))
        np.testing.assert_array_equal(p.radius[:, :10], items[0][2].radius)

    def test_gap_and_cycle(self):
        a = np.full((50, 3), 60.0)
        b = a.copy()
        b[0, 0] = np.nan
        b[1, 0] = 64.0
        b[2, :] = 81.0
        good = agreement(a, b)
        self.assertFalse(good[:3].any())
        self.assertTrue(good[3:].all())
        from roll import Rim

        x, y, z = [Rim(i, a) for i in range(3)]
        self.assertEqual(list(paths([(z, x, 9), (y, z, 33), (x, y, 55)])), [[0, 1, 2]])

    def test_frozen_bridges(self):
        with (ROOT / "roll-strips.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 65)
        self.assertEqual(int(rows[0]["vertices"]), 2369222)
        with (ROOT / "roll-seams.csv").open() as f:
            support = list(csv.DictReader(f))
        self.assertEqual(len(support), 82)
        self.assertTrue(
            all(int(r["center"]) <= int(r["probes"]) <= int(r["n"]) for r in support)
        )
        self.assertEqual(sum(int(r["center"]) for r in support), 9150)
        self.assertEqual(sum(int(r["same3"]) for r in support), 5108)
