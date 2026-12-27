"""Exercise inference, masks and TIFXYZ export on a small synthetic stack."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch as mock

import numpy as np
import zarr
from PIL import Image

from anchors import correct, drape, lattice, read_pins, suggest
from front import bend
from march import load, offsets, profiles
from pin_demo import inputs
from prepare import Volume
from repair import read_mesh, write_mesh
from scan import Local, Tiles, Window
from tracer import extend, masked, patch, seed_patch


class TestTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        path = cls.folder / "example.zarr"
        z, y, x = np.ogrid[:150, :166, :340]
        h = z - 70 - 0.05 * (x - 256)
        cls.image = (
            65 + 45 * np.cos(0.52 * h) + 10 * np.sin(0.7 * x + 0.4 * y)
        ).astype("u1")
        a = zarr.open(
            str(path), mode="w", shape=cls.image.shape, dtype="u1", chunks=(42, 39, 81)
        )
        a[:] = cls.image
        cls.scan = Local(path)
        cls.weights = load()
        y, x = np.indices((13, 15), dtype="f4")
        cls.grid = np.stack((220 + 5 * x, 45 + 5 * y, 68.2 + 0.25 * x), -1)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_windows(self):
        win = Window(self.scan, [115, 31, 30], [344, 200, 157])
        np.testing.assert_array_equal(
            win.crop([5, 5, 4], [225, 135, 120]), self.image[34:, 36:, 120:]
        )
        with self.assertRaises(ValueError):
            win.require([-1, 0, 0], [1, 1, 1])

    def test_halo(self):
        p = self.grid.reshape(-1, 3)
        u = np.zeros_like(p)
        u[:, 0] = 1
        v = np.roll(u, 1, axis=1)
        direct = profiles(self.image, p, u, v)
        scan = Tiles(self.scan, [230, 50, 60])
        via_tiles = profiles(scan, (p - scan.origin).astype("f4"), u, v)
        np.testing.assert_allclose(via_tiles, direct, atol=0.001)
        np.testing.assert_allclose(
            offsets(self.weights, direct),
            -offsets(self.weights, direct[:, :, ::-1]),
            atol=2e-6,
        )

    def test_single_seed(self):
        seed = np.array([256, 80, 70], np.float32)
        mesh = seed_patch(self.scan, seed, 12, self.weights)
        self.assertEqual(mesh.shape, (25, 25, 3))
        np.testing.assert_array_equal(mesh[12, 12], seed)
        self.assertTrue(np.isfinite(mesh).all())
        with self.assertRaises(ValueError):
            seed_patch(self.scan, seed, 11, self.weights)

    def test_free_edge(self):
        result = extend(self.scan, self.grid[:, :8], 9, self.weights)
        self.assertEqual(result.shape, (13, 17, 3))
        np.testing.assert_array_equal(result[:, :8], self.grid[:, :8])
        self.assertTrue((result[:, -1, 0] > result[:, 7, 0]).all())

    def test_masked_inputs(self):
        known = np.zeros(self.grid.shape[:2], bool)
        known[:, 1:6] = True
        target = np.zeros_like(known)
        target[:, 6:] = True
        expected = patch(self.scan, self.grid, known, target, 5, self.weights)
        poisoned = self.grid.copy()
        poisoned[~known] = np.nan
        actual = patch(self.scan, poisoned, known, target, 5, self.weights)
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(actual[known], self.grid[known])
        self.assertTrue((actual[:, 0] == -1).all())
        with self.assertRaises(ValueError):
            patch(self.scan, self.grid, known, known | target, 5, self.weights)
        target[:, 6:9] = False
        with self.assertRaises(ValueError):
            patch(self.scan, self.grid, known, target, 5, self.weights)

    def test_hole_and_scale(self):
        area = np.zeros(self.grid.shape[:2], bool)
        area[3:-3, 4:-4] = True
        np.testing.assert_allclose(bend(self.grid, ~area), self.grid, atol=0.0001)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_mesh(
                root / "input", np.where(area[..., None], -1, self.grid), scale=0.2
            )
            for name, m in (("area", area), ("known", ~area)):
                Image.fromarray(m).save(root / (name + ".png"))
            masked(
                self.scan,
                root / "input",
                root / "known.png",
                root / "area.png",
                root / "result",
                self.weights,
            )
            actual, meta = read_mesh(root / "result", native=False)
            self.assertEqual(meta["scale"], [0.2, 0.2])
            np.testing.assert_array_equal(actual[~area], self.grid[~area])
            self.assertTrue((actual[area, 2] > 0).all())
            with self.assertRaises(ValueError):
                read_mesh(root / "result")
            with self.assertRaises(FileExistsError):
                write_mesh(root / "result", actual)

    def test_lattice(self):
        dense, keep = lattice(self.grid[:10:3, :10:3], 8)
        self.assertEqual(dense.shape, (25, 25, 3))
        q = drape(self.scan, dense, keep, self.weights)
        np.testing.assert_array_equal(q[keep], dense[keep])
        with self.assertRaises(ValueError):
            lattice(self.grid, 5)
        self.assertEqual(len(inputs()), 9)
        for g in inputs().values():
            self.assertTrue(np.isfinite(g).all())

    def test_corrections(self):
        fixed = np.zeros(self.grid.shape[:2], bool)
        fixed[:, :4] = True
        pins = suggest(fixed, ~fixed, 4)
        self.assertEqual(pins.sum(), 4)
        self.assertFalse((pins & fixed).any())
        targets = self.grid[pins] + [0, 0, 1]
        corrected = correct(
            self.scan, self.grid, fixed, ~fixed, pins, targets, self.weights
        )
        np.testing.assert_array_equal(corrected[fixed], self.grid[fixed])
        np.testing.assert_allclose(corrected[pins], targets, atol=1e-5)
        with self.assertRaises(ValueError):
            correct(
                self.scan,
                self.grid,
                fixed,
                ~fixed,
                fixed,
                self.grid[fixed],
                self.weights,
            )

    def test_pin_file(self):
        path = self.folder / "pins.csv"
        path.write_text("row,col,x,y,z\n2,7,105,90,120\n")
        area = np.ones((6, 8), bool)
        sites, values = read_pins(path, area)
        self.assertTrue(sites[2, 7])
        np.testing.assert_array_equal(values, [[105, 90, 120]])
        area[2, 7] = False
        with self.assertRaises(ValueError):
            read_pins(path, area)

    def test_absent_archive_chunk(self):
        vol = Volume.__new__(Volume)
        vol.cache = self.folder
        vol.url = "https://example.invalid"
        vol.end = np.array([256, 256, 256])
        vol.fill = 0
        with mock("prepare.get", side_effect=FileNotFoundError):
            self.assertFalse(vol.read((1, 0, 1)).any())
            self.assertTrue((vol.cache / "1_0_1.fill").exists())
            with self.assertRaises(ValueError):
                vol.read((0, 0, 2))
        with (
            mock("prepare.get", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            vol.read((0, 0, 0))
