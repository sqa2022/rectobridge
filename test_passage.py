import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from passage import build
from passage_fibres import trace
from passage_input import Sheet, faces
from passage_score import extend, score, span
from radial_audit import Distances


def plane(name, start, z=1.0):
    r, c = np.indices((51, 30), dtype="f")
    p = np.stack([c + start + 1, r + 1, np.full_like(r, z)], axis=2)
    return Sheet(name, p, 1.0, 0.1, {})


class PassageTest(unittest.TestCase):
    def test_join_out_of_order_and_account_for_overlap(self):
        for seed in (11, 42):
            with TemporaryDirectory() as tmp:
                grids = [plane("w20", 25), plane("w61", 0), plane("w10", 50)]
                made = build(grids, Path(tmp) / "strip", seed)
                self.assertCountEqual(
                    [(e["left"], e["right"]) for e in made["links"]],
                    [("w61", "w20"), ("w20", "w10")],
                )
                self.assertEqual(made["native_largest_mm2"], 29 * 50)
                self.assertEqual(made["joined_largest_mm2"], 79 * 50)
                self.assertEqual(made["unique_mm2"], 79 * 50)

    def test_two_plausible_continuations_stay_separate(self):
        with TemporaryDirectory() as tmp:
            grids = [plane("w1", 0), plane("w2", 25), plane("w3", 25, 1.02)]
            self.assertEqual(build(grids, Path(tmp) / "strip")["links"], [])

    def test_missing_layer_and_torn_grid(self):
        with TemporaryDirectory() as tmp:
            grids = [plane("w1", 0), plane("w2", 25, 2.0)]
            self.assertEqual(build(grids, Path(tmp) / "strip")["links"], [])
        xyz = grids[0].xyz.copy()
        xyz[20:] += 12
        self.assertEqual(faces(xyz, 1.0).sum(), 49 * 29)

    def test_edges_cannot_cross_twice_in_one_step(self):
        events = [(1, 0, 1), (1, 1, 2)]
        a = np.array([0, 1, 2])
        np.testing.assert_array_equal(extend(a, events), [0, 0, 1])
        np.testing.assert_array_equal(extend(a, events + [(2, 1, 2)]), [0, 0, 0])

    def test_overlapping_runs_count_only_forced_breaks(self):
        start = np.array([0, 2, 3, 4, 8, 12, 17])
        end = np.array([4, 3, 7, 10, 10, 16, 18])
        longest, jumps = span(start, end, np.array([0, 12, 19]))
        np.testing.assert_array_equal(longest, [6, 4])
        np.testing.assert_array_equal(jumps, [1, 1])

    def test_unknown_gap_and_fibre_boundaries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build([plane("w1", 0), plane("w2", 29)], root / "strip")
            np.savez(root / "lengths.npz", counts=[4, 4], steps=[1.0, 1.0])
            for w, ids, x in [
                ("w1", [0, 1, 4], [27, 28, 28]),
                ("w2", [2, 3, 6, 7], [0, 1, 0, 1]),
            ]:
                n = len(ids)
                np.savez(root / (w + ".npz"), i=ids, mm=np.zeros(n), y=np.ones(n), x=x)
            a, b = score(root, root / "strip", 0.042)
            self.assertEqual((a["native_mm"], a["joined_mm"]), (1, 3))
            self.assertEqual((a["native_breaks"], a["joined_breaks"]), (1, 0))
            self.assertEqual(
                (b["outside"], b["joined_mm"], b["joined_breaks"]), (1, 1, 0)
            )

    def test_sample_spacing(self):
        p, step = trace(np.array([[0, 1, 1], [0, 1, 1], [80, 1, 1]]))
        self.assertEqual(len(p), 4)
        self.assertAlmostEqual(step * 3, 80)

    @unittest.skipUnless(os.environ.get("PASSAGE_LIB"), "requires radial_distance.cpp")
    def test_closest_cell_matches_and_resets(self):
        with Distances(os.environ["PASSAGE_LIB"], [[1.5, 1.5, 1.25]], limit=0.5) as q:
            p = plane("w077", 0)
            mask = faces(p.xyz, 1) > 0
            q.cells(p.xyz, mask)
            self.assertEqual(q.nearest[0], 0)
            self.assertAlmostEqual(q.d2[0], 0.25**2)
            mask[0, 0] = False
            q.cells(p.xyz, mask)
            self.assertEqual(q.nearest[0], -1)
