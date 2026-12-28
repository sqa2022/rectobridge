import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("windingjoin"), "requires the Winding Join reference"
)
class WindowTest(unittest.TestCase):
    def setUp(self):
        from windingjoin.geometry import Grid
        from window_align import attempt

        y, x = np.indices((164, 190))

        def grid(name, offset):
            p = np.stack(
                (100 + 18 * (x + offset), 500 + 18 * y, 3000 + 0 * y), -1
            ).astype("f")
            return Grid(name, p, np.ones_like(x, dtype=bool), 18, (1, -1), 0.168516)

        self.a = grid("outside", 0)
        self.b = grid("inside", 154)
        self.result = attempt(self.a, self.b, 80.0)

    def test_realistic_spacing_and_source_orientation(self):
        from window_replay import export

        xyz, owner, *_ = self.result
        self.assertGreater((owner != 0).mean(), 0.90)
        with TemporaryDirectory() as path:
            out = Path(path) / "surface"
            error = export(out, self.result, self.a, self.b, "0211", 80)
            self.assertLess(error, 0.0001)
            with np.load(out / "source.npz") as z:
                for k, src in ((1, self.a), (2, self.b)):
                    cells = z["rc"][owner == k].round().astype(int)
                    real = src.xyz[:, ::-1][tuple(cells.T)]
                    np.testing.assert_allclose(real, xyz[owner == k], atol=0.001)

    def test_rejects_tampering(self):
        from window_replay import verify

        xyz, owner, rc, uv, *_ = self.result
        xyz[owner == 2] += 1
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            verify(xyz, owner, rc, uv, self.a, self.b)
        rc[owner == 1] = -1
        with self.assertRaisesRegex(ValueError, "out-of-bounds"):
            verify(xyz, owner, rc, uv, self.a, self.b)

    def test_parallel_sheet_is_rejected(self):
        from windingjoin.patch import JoinRejected
        from window_align import attempt

        self.b.xyz[..., 2] += 9
        with self.assertRaises(JoinRejected):
            attempt(self.a, self.b, 80)

    def test_user_pair(self):
        from join_window import join
        from repair import write_mesh

        with TemporaryDirectory() as path:
            a, b, out = [Path(path) / x for x in ("outside", "inside", "joined")]
            for folder, g in ((a, self.a), (b, self.b)):
                write_mesh(folder, g.xyz[:, ::-1], scale=1 / g.step)
            count, err = join("0211", a, b, 80, out)
            self.assertGreater(count, 20000)
            self.assertLess(err, 0.0001)
            with self.assertRaises(FileExistsError):
                join("0211", a, b, 80, out)

    def test_compact_correction_on_planar_pair(self):
        from window_align import build, match, p
        from window_replay import verify

        a = match(self.a, self.b)
        center = p.robust_center(a, 80, self.a.mm)
        out = build(self.a, self.b, center, a, compact=True)
        self.assertLess(verify(*out[:4], self.a, self.b), 1e-4)
