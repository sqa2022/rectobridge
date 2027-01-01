import json
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from passage import build
from repair import read_mesh
from strip_cut import cut
from strip_export import export, route, select
from strip_ink import differences, windows
from strip_review import seams
from test_passage import plane


class ExportTest(unittest.TestCase):
    def test_export_split_and_rejoin(self):
        maps = [plane("w3", 50), plane("w1", 0), plane("w2", 25)]
        for s in maps:
            s.meta = {
                "scale": [0.1, 0.1],
                "volume_uuid": "sample",
                "scale_factor": 0.25,
            }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(maps, root / "graph")
            names = route(root / "graph")
            self.assertEqual(names, ["w1", "w2", "w3"])
            parts, cuts = select(root / "graph", maps, names)
            item = export(root / "full", parts, cuts, [], {})["segments"][0]
            self.assertEqual(item["connected_seams"], 2)
            grid, meta = read_mesh(root / "full/full-1", native=False)
            self.assertEqual(uuid.UUID(meta["uuid"]).version, 4)
            self.assertEqual(meta["volume_uuid"], "sample")
            self.assertEqual(meta["scale_factor"], 0.25)
            self.assertEqual(len(list(seams(root / "full"))), 2)
            for row in seams(root / "full", True):
                _, r, c, a, i, j, b, k, l, *xyz = row
                np.testing.assert_allclose(xyz[:3], grid[r, c - 1] * 4)
                np.testing.assert_allclose(xyz[3:], grid[r, c] * 4)
                np.testing.assert_allclose(
                    xyz[:3], parts[names.index(a)].xyz[i, j] * 40
                )
                np.testing.assert_allclose(
                    xyz[3:], parts[names.index(b)].xyz[k, l] * 40
                )
            items = export(root / "split", parts, cuts, ["w1"], {})["segments"]
            self.assertEqual(len(items), 2)
            original, _ = read_mesh(root / "split/split-1", native=False)
            np.testing.assert_array_equal(original, parts[0].xyz * 10)
            export(root / "again", parts, cuts, [], {})
            for key in "xyz":
                self.assertEqual(
                    (root / "again/again-1" / (key + ".tif")).read_bytes(),
                    (root / "full/full-1" / (key + ".tif")).read_bytes(),
                )
            with self.assertRaises(ValueError):
                export(root / "bad", parts, cuts, ["w3"], {})
            with self.assertRaises(FileExistsError):
                export(root / "full", parts, cuts, [], {})

    def test_separated_sheets_are_not_exported_together(self):
        a, b = plane("w1", 0), plane("w2", 29, 3.0)
        contacts = np.array([(i, 28, i, 0) for i in range(45)])
        self.assertIsNone(cut(a.xyz, b.xyz, a.pitch, contacts))

    def test_rows_with_a_gap_stay_open(self):
        a, b = plane("w1", 0), plane("w2", 29)
        b.xyz[21:30] = 0
        contacts = np.array([(i, 28, i, 0) for i in range(45)])
        chosen = cut(a.xyz, b.xyz, 1, contacts)
        self.assertFalse(((chosen.rows >= 20) & (chosen.rows < 30)).any())

    def test_routes_stop_at_rejected_or_unreachable_seams(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {"maps": ["a", "b", "c"], "links": [{"left": "a", "right": "b"}]}
            (root / "strip.json").write_text(json.dumps(data))
            self.assertEqual(route(root, "a", "b"), ["a", "b"])
            with self.assertRaises(ValueError):
                route(root, "a", "c")

    def test_ink_control_has_identical_endpoint_margins(self):
        scores = np.tile(np.arange(5)[:, None], (1, 4))
        for direct, offset in differences(scores):
            self.assertEqual(direct, 0)
            self.assertGreater(offset, 0)
        scores[:, 2] = 6
        direct, offset = list(differences(scores))[1]
        self.assertAlmostEqual(direct, offset)

    def test_ink_windows_exclude_holes_and_ct_tile_edges(self):
        plan = [{"map": "a", "column": 0}, {"map": "b", "column": 2}]
        grid = np.full((7, 4, 3), 64.0)
        self.assertEqual(len(list(windows(grid, plan))), 1)
        grid[3, 2, 0] = 127
        self.assertFalse(list(windows(grid, plan)))
        grid[3, 2, 0] = -1
        self.assertFalse(list(windows(grid, plan)))
