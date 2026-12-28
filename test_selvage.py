import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from join_ply import check_strip, header, layout, write_strip
from join_roll import experiments, inspect_maps, recipe
from selvage import StripJoin, largest_sheet, links, margin, monotone, paths


def plane(start=0, z=10):
    r, c = np.indices((32, 24))
    return (16 * np.stack([c + start + 2, r + 2, np.full_like(c, z)], -1)).astype("f")


def edge(p, side, cut=0):
    marks = np.ones(p.shape[:2], bool)
    marks[:cut] = False
    return margin(p, marks, largest_sheet(p), 16, side)


class SeamTests(unittest.TestCase):
    def test_unknown_order_and_missing_map(self):
        a, b, c = [plane(i * 24) for i in range(3)]
        e = [edge(x, 1) for x in [b, c, a]]
        s = [edge(x, -1) for x in [b, c, a]]
        (run,) = paths(links(e, s))
        self.assertEqual(
            [(j.src, j.dst, len(j.rc)) for j in run], [(2, 0, 31), (0, 1, 31)]
        )
        self.assertFalse(list(links(e[1:], s[1:])))

    def test_exclude_marked_rows_and_displaced_neighbour(self):
        a, b = plane(), plane(24)
        (link,) = links([edge(a, 1, 9), edge(b, 1)], [edge(a, -1), edge(b, -1)])
        self.assertEqual(link.rc[:, 0].min(), 9)
        b[:, :, 2] += 4
        self.assertFalse(
            list(links([edge(a, 1), edge(b, 1)], [edge(a, -1), edge(b, -1)]))
        )

    def test_short_contact_and_empty_map(self):
        a, b = plane(), plane(24)
        self.assertFalse(
            list(links([edge(a, 1, 19), edge(b, 1)], [edge(a, -1), edge(b, -1)]))
        )
        self.assertEqual(len(edge(a * 0, 1).row), 0)
        self.assertFalse(
            list(links([edge(a * 0, 1), edge(b, 1)], [edge(a, -1), edge(b, -1)]))
        )

    def test_hole_and_island(self):
        p = plane()
        p[3] = -1
        f = largest_sheet(p)
        self.assertFalse(f[:4].any())
        self.assertTrue(f[4:].all())
        self.assertGreaterEqual(edge(p, 1).row.min(), 4)

    def test_ambiguous_outgoing_incoming_and_cycle(self):
        def runs(pairs):
            return list(paths(StripJoin(a, b, None, None) for a, b in pairs))

        self.assertFalse(runs([(1, 2), (2, 1)]))
        self.assertFalse(runs([(1, 2), (1, 3)]))
        self.assertFalse(runs([(1, 2), (3, 2)]))

    def test_corner_or_repeated_edges_excluded(self):
        rc = np.array(
            [[0, 8, 3, 1], [1, 8, 4, 1], [1, 8, 5, 1], [2, 7, 5, 1], [4, 6, 7, 1]]
        )
        np.testing.assert_array_equal(
            monotone(rc, np.array([0.1, 0.1, 0.9, 0.3, 0.1])), [0, 1, 4]
        )

    def test_ply_roundtrip_and_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["PHerc0139_t008", "PHerc0139_t004", "PHerc0139_t011"]
            for i, name in enumerate(names):
                p = plane(24 * i)
                folder = root / name
                folder.mkdir()
                for k, c in enumerate("xyz"):
                    tifffile.imwrite(folder / (c + ".tif"), p[..., k])
                tifffile.imwrite(folder / "mark.tif", np.ones(p.shape[:2], "u1"))
            ends, starts, l, r, sizes = inspect_maps(root, names, 16)
            runs, stats = experiments(ends, starts, l, r)
            self.assertEqual(len(stats["assembled"]), 2)
            doc = recipe("PHerc0139", names, sizes, runs[0])
            doc = json.loads(json.dumps(doc))
            path = root / "check.ply"
            offset, nv, nf = write_strip(root, doc, path)
            self.assertEqual(check_strip(root, doc, path), (nv, nf))
            self.assertEqual(nv, 3 * 32 * 24)
            self.assertEqual(nf, 31 * (23 * 3 + 2))
            with path.open("r+b") as f:
                f.seek(offset)
                f.write(bytes(4))
            with self.assertRaisesRegex(ValueError, "Vertex"):
                check_strip(root, doc, path)
            with self.assertRaises(FileExistsError):
                write_strip(root, doc, path)
            doc["sources"][0] = "../not-a-chart"
            with self.assertRaises(ValueError):
                layout(doc)

    def test_limits(self):
        with self.assertRaises(ValueError):
            header(["x"], 2**31, 0)
        with self.assertRaises(ValueError):
            list(links([], []))
