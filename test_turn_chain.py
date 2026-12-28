import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("windingjoin"), "requires Winding Join")
class StripTest(unittest.TestCase):
    @staticmethod
    def sheets():
        from windingjoin.geometry import Grid

        y, x = np.indices((86, 135))
        for i in range(3):
            xyz = np.stack(
                (200 + 18 * (x + 108.3 * i), 200 + 18 * y, 500 + 0 * y), axis=-1
            )
            yield Grid(
                str(i), xyz.astype("f"), np.ones_like(x, bool), 18, (1, 1), 0.168516
            )

    def test_join_three_maps_and_read_back(self):
        from chain_run import save
        from turn_chain import link

        g = list(self.sheets())
        links = [link(g[0], g[1]), link(g[1], g[2])]
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "joined"
            rows = [{}, {}]
            info, _ = save(dest, g, links, rows)
            self.assertEqual(info["maps"], 3)
            self.assertGreater(info["nodes"], 26000)
            self.assertLess(info["original"], info["nodes"])
            self.assertLess(info["source_error"], 0.001)
            for row in rows:
                self.assertGreater(row["rows"], 70)
            with np.load(dest / "source.npz") as data:
                # The displacement tapers off before the following seam.
                rc = data["rc"]
                self.assertTrue(51.7 < rc[42, 160, 1] < 52)
                np.testing.assert_array_equal(rc[42, 190], [42, 82])
            with self.assertRaises(FileExistsError):
                save(dest, g, links, rows)

    def test_check_each_end_and_addresses(self):
        from chain_check import audit, source_error
        from turn_chain import assemble, link

        g = list(self.sheets())
        links = [link(g[0], g[1]), link(g[1], g[2])]
        xyz, owner, uv, origins = assemble(g, links)
        links[0].same[:] = False
        with self.assertRaisesRegex(ValueError, "support"):
            list(audit(xyz, owner, uv, origins, links))
        xyz[owner == 2] += 1
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            source_error(xyz, owner, uv, g)

    def test_disconnected_and_corner_contact(self):
        from turn_chain import largest

        mask = np.zeros((9, 9), bool)
        mask[:4, :4] = True
        mask[3:, 3:] = True
        self.assertEqual(largest(mask).sum(), 36)

    def test_crossings_in_both_directions(self):
        from chain_probe import edges

        labels = np.array([[1, 2, 1], [2, 1, 0]])
        pairs = edges(labels, 1)
        self.assertEqual(len(pairs), 5)
        result = labels[pairs[..., 0], pairs[..., 1]]
        np.testing.assert_array_equal(result, [[1, 2]] * 5)
        np.testing.assert_array_equal(abs(pairs[:, 0] - pairs[:, 1]).sum(1), np.ones(5))

    def test_rank_without_names(self):
        from windingjoin.geometry import Grid

        from turn_chain import order

        y, x = np.indices((30, 50))
        t = (x + 0.25) * 2 * np.pi / 50
        stack = []
        for r in [300, 340, 280, 320]:
            xyz = np.stack(
                (600 + r * np.cos(t), 600 + r * np.sin(t), 100 + y * 20), axis=-1
            )
            stack.append(
                Grid("anon", xyz.astype("f"), np.ones_like(x, bool), 20, (1, 1), 0.18)
            )
        seq, votes, _ = order(stack, (600, 600), rows=20, angles=50)
        np.testing.assert_array_equal(seq, [1, 3, 0, 2])
        np.testing.assert_array_equal(votes, [1, 1, 1])

    def test_jumps_use_only_neighbours_on_each_side(self):
        from turn_chain import guard, patch, spacing

        radius = np.arange(110, 0, -10)[:, None] + np.linspace(1, 9, 100)
        self.assertAlmostEqual(spacing(radius, 1, 2), 1)
        self.assertAlmostEqual(spacing(radius, 2, 5), 3)
        radius[3:5] = np.nan
        self.assertAlmostEqual(spacing(radius, 2, 5), 3)
        guard(0.9, 1)
        for args in ((0.58, 1), (0.9, 2), (0.9, 0.2), (0.9, None)):
            with self.assertRaises(patch.JoinRejected):
                guard(*args)

    def test_low_support_and_volume_mismatch(self):
        from turn_chain import link, patch

        a, b, c = self.sheets()
        with self.assertRaises(patch.JoinRejected):
            link(a, c)
        b.volume_uuid = "other"
        with self.assertRaisesRegex(ValueError, "volume"):
            link(a, b)
