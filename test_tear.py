import unittest

from tear import choose, rank
from tear_score import check


class TestTear(unittest.TestCase):
    def test_order_and_identity_are_irrelevant(self):
        items = [
            {"name": "A", "strength": 3.3, "from_extension_um": 91},
            {"name": "B", "strength": 3.8, "from_extension_um": 302},
        ]
        for seq in (items, items[::-1]):
            self.assertEqual(choose(seq), {"review": "A", "match": "A"})

    def test_no_match_on_weak_evidence(self):
        self.assertEqual(rank([1, 0], [45, 500]), (0, None))
        self.assertEqual(rank([3.9, 1], [260, 520]), (0, None))
        self.assertEqual(rank([0, 4.5], [220, 292]), (1, 1))

    def test_abstain_on_ties_and_shortlists(self):
        for x, y in [([], []), ([10], [1]), ([6, 6], [3, 18])]:
            self.assertEqual(rank(x, y), (None, None))

    def test_bad_measurement(self):
        for x, y in [
            ([1], [1, -1]),
            ([0], [-1]),
            ([float("inf")], [1]),
            ([1], [float("nan")]),
        ]:
            with self.assertRaises(ValueError):
                rank(x, y)

    def test_control_deletes_every_valid_candidate(self):
        trial = {
            "strength": [0, 8, 5, 0.1],
            "from_extension_um": [99, 95, 99, 205],
            "right": [False, True, True, False],
            "both_right": False,
            "both_sure": False,
        }
        r = check([trial])
        self.assertEqual((r["gained"], r["right"], r["absent_called"]), (1, 1, 0))
        trial["right"] = [False, True, False, False]
        self.assertEqual(check([trial])["absent_called"], 1)
