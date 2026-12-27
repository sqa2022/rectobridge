"""Restriction to approved positions, winding fit and compressed mask I/O."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numcodecs import Blosc

from front import spread
from ripple import M7, SIDE, Surface, adjust, follow
from turn_test import cm2
from winding import align, initialize


class Wave:
    """Parallel, rippled sheets. No sampling outside a public scan is needed."""

    def at(self, xyz):
        x, _, z = np.moveaxis(xyz, -1, 0)
        height = z - 90 - 2 * np.sin((x - 100) / 27)
        return (np.cos(height * 2 * np.pi / 13) > 0.65).astype("f4")


def lattice(h=15, w=19, step=5):
    y, x = np.indices((h, w), dtype="f4") * step
    return np.stack((x + 100, y + 50, 90 + 2 * np.sin(x / 27)), axis=2)


class TestWave(unittest.TestCase):
    def test_hidden_coordinates_do_not_affect_trace(self):
        for open_side in (False, True):
            g = lattice()
            area = np.zeros(g.shape[:2], bool)
            area[4:11, 4 : (None if open_side else -4)] = True
            k = ~area
            pred = follow(Wave(), g, k, area, 5.0)
            g[area] = np.nan
            new = follow(Wave(), g, k, area, 5.0)
            np.testing.assert_array_equal(pred, new)
            np.testing.assert_array_equal(new[k], g[k])
            self.assertTrue(np.isfinite(new).all())
            self.assertLess(np.max(np.abs(new[area, 2] - 90)), 5)

    def test_repeat_a_manual_correction(self):
        g = lattice()
        known = np.zeros(g.shape[:2], bool)
        known[:, :5] = True
        pins = np.zeros_like(known)
        pins[3, 11] = pins[12, 13] = True
        target = g[pins].copy()
        target[:, 2] += 1
        q = adjust(Wave(), g, known, ~known, pins, target)
        np.testing.assert_array_equal(q[known], g[known])
        np.testing.assert_array_equal(q[pins], target)
        with self.assertRaises(ValueError):
            adjust(Wave(), g, known, ~known, pins, target[:1])

    def test_one_dimensional_seed_rejected(self):
        g = lattice()
        k = np.zeros(g.shape[:2], bool)
        k[:, 0] = True
        with self.assertRaises(ValueError):
            spread(None, g, k, ~k, 5, None)

    def test_position_of_missing_pins(self):
        g = lattice(4, 5, step=80)
        g[1, 2] = -1
        q, ok, pins = initialize(g, 4)
        np.testing.assert_array_equal(q[::4, ::4], g)
        self.assertFalse(ok[3, 7])
        self.assertTrue(ok[8, 8])
        self.assertEqual(pins.sum(), 19)
        self.assertTrue((q[~ok] == -1).all())

    def test_native_chord(self):
        true = lattice(17, 17, step=20.5)
        base, valid, keep = initialize(true[::8, ::8], 8)
        q = align(Wave(), base, valid, keep)
        np.testing.assert_array_equal(q[keep], true[keep])
        before = np.linalg.norm(base[~keep] - true[~keep], axis=1)
        after = np.linalg.norm(q[~keep] - true[~keep], axis=1)
        self.assertLess(after.mean(), 0.7 * before.mean())

    def test_area_needs_all_corners(self):
        g = lattice(3, 3)
        g[..., 2] = 50
        v = np.ones((3, 3), bool)
        self.assertAlmostEqual(cm2(g, v), 100 * (9.362e-4) ** 2)
        v[1, 1] = False
        self.assertEqual(cm2(g, v), 0)


class TestBlock(unittest.TestCase):
    def test_byte_offsets_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            layout = {
                "chunks": [SIDE] * 3,
                "dtype": "|u1",
                "fill_value": 0,
                "order": "C",
                "zarr_format": 2,
                "filters": None,
                "dimension_separator": "/",
                "compressor": {"id": "blosc"},
                "shape": [SIDE, 2 * SIDE, 2 * SIDE],
            }
            (cache / ".zarray").write_text(json.dumps(layout))
            pixels = np.zeros((SIDE,) * 3, "u1")
            pixels[9, 14, 3] = 255
            (cache / "0_1_0").write_bytes(Blosc(cname="zstd").encode(pixels))
            v = Surface(cache)
            with patch("ripple.get", side_effect=FileNotFoundError) as get:
                np.testing.assert_array_equal(
                    v.at(np.array([[3, 206, 9], [3, 205, 9], [195, 14, 9]])), [1, 0, 0]
                )
                get.assert_called_once_with(M7 + "/0/0/1")
            with self.assertRaises(ValueError):
                v.at(np.array([[1, 2, SIDE]]))
            with (
                patch("ripple.get", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                v.at(np.array([[1, 2, 3]]))
            self.assertFalse((cache / "0_0_0").exists())
            with self.assertRaises(ValueError):
                Surface(cache, M7 + "-other")
