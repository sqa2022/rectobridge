import unittest

import numpy as np

from layer_order import decide, order_vote
from layer_panels import Panel, verify
from layer_reciprocal import best, compare, signature
from layer_section import Layer


def flat(z, first, pitch):
    y, x = np.indices((70, 100)) * pitch
    return Layer(np.stack((x + 10, y + first, np.full_like(y, z)), axis=2), pitch)


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.stack = np.repeat(np.arange(-3, 4)[:, None] * 0.25, 15, axis=1)

    def test_disjoint_meshes(self):
        near = [flat(8 + z, 10, 0.1) for z in range(-3, 4)]
        far = [flat(8 + z + 0.15, 19, 0.12) for z in (1, 0, -1, -2, -3, 3, 2)]
        front = near[3].front("below", 6.8, 5, 6, 2.4)
        a, b = front.bank(near, False), front.bank(far, True)
        panel = Panel(
            a, b, np.array([5, 1, 4]), np.array([1, 2, 0]), np.array([180, 90, 190])
        )
        result = panel.predict()
        self.assertEqual((result.review, result.match), (1, 1))
        verify(panel, result, np.random.default_rng(44))

    def test_catalogue_veto(self):
        # Correct physical sheet is present but not on the shortlist.
        result = decide(self.stack, self.stack, [2, 0], [7, 0], [20, 500])
        self.assertEqual(result.review, 0)
        self.assertIsNone(result.match)

    def test_disagreement(self):
        result = decide(self.stack, self.stack, [0, 3], [5, 1], [100, 100])
        self.assertEqual(result.review, 1)
        self.assertIsNone(result.match)
        self.assertIsNone(decide(self.stack, self.stack, [0, 3]).match)

    def test_missing_and_tied(self):
        empty = np.empty((3, 0))
        self.assertIsNone(decide(empty, empty, [1, 2]).review)
        self.assertIsNone(decide(empty, empty, [1, 2], [9, 0], [10, 100]).match)
        tied = self.stack.copy()
        tied[2] = tied[3]
        self.assertIsNone(decide(self.stack, tied, [2, 3]).review)
        self.assertIsNone(decide(self.stack, self.stack, [2]).review)
        self.assertIsNone(decide(self.stack, self.stack, []).review)
        short = self.stack.copy()
        short[3, :12] = np.nan
        self.assertIsNone(decide(self.stack, short, [2, 3], [1, 2], [100, 100]).match)

    def test_shapes(self):
        for ids in (2, [0, 0], [-1], [7], [1.5]):
            with self.assertRaises(ValueError):
                decide(self.stack, self.stack, ids)
        with self.assertRaises(ValueError):
            order_vote(self.stack, self.stack[:, :2])
        with self.assertRaises(ValueError):
            decide(self.stack, self.stack, [1, 2], [2], [15, 0])
        with self.assertRaises(ValueError):
            decide(self.stack, self.stack, [1, 2], [1, 2], [20, -5])
        with self.assertRaises(ValueError):
            flat(10, 10, 0.1).front("below", 0.3, 5, 2, 3)

    def test_texture(self):
        rng = np.random.default_rng(20)
        wave = rng.normal(size=(3, 11, 241))
        far = np.roll(wave[[2, 0, 1]], 12, -1)
        mat = compare(wave, far)
        np.testing.assert_array_equal(mat.argmax(1), [1, 2, 0])
        np.testing.assert_allclose(compare(far, wave), mat.T, atol=1e-8)
        self.assertIsNone(best(np.zeros(2)))
        profiles, heights = signature(np.zeros((3, 361, 241)), np.zeros((3, 3, 241)))
        self.assertFalse(profiles.any())
        self.assertTrue(np.isnan(heights).all())
