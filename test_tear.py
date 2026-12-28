import unittest

from tear import choose, rank
from tear_score import check


class TestTear(unittest.TestCase):
    def test_supplement_without_original_verdict(self):
        from selective_score import compare, supplement

        sample = {
            "strength": {"b": 0, "a": 5, "c": 4},
            "from_extension_um": {"a": 100, "b": 600, "c": 170},
            "from_truth_um": {"c": 42, "b": 800, "a": 0},
        }
        rows = list(supplement([{"skipped": "missing"}, sample]))
        result = compare("early", "tears.json", rows)
        self.assertEqual(result["cases"], 1)
        self.assertEqual(result["selective_right"], 1)
        self.assertEqual(result["selective_absent_called"], 0)
        self.assertEqual(result["fiberjoin_first"], "")
        self.assertIsNone(check(rows)["fiberjoin_match"])

    def test_selective_distinguishes_close_neighbour_and_strong_signal(self):
        self.assertEqual(rank([2, 0], [36, 400], selective=True), (0, 0))
        self.assertEqual(rank([2, 1.5], [36, 42], selective=True), (0, None))
        self.assertEqual(rank([0, 0], [20, 500], selective=True), (0, None))
        self.assertEqual(rank([5, 0], [300, 500], selective=True), (0, 0))
        self.assertEqual(rank([5, 0], [1800, 2200], selective=True), (0, None))
        self.assertEqual(rank([5, 5], [90, 90], selective=True), (None, None))
        with self.assertRaises(ValueError):
            rank([5, 0], [90, 90], selective=True, adaptive=True)

    def test_selective_invariant_to_unrelated_distant_sheets(self):
        cases = [("near", 2, 36), ("other", 0, 400), ("far", 3, 2500)]
        for scenario in (cases[:2], cases, cases[::-1]):
            rows = [
                {"name": n, "strength": s, "from_extension_um": d}
                for n, s, d in scenario
            ]
            self.assertEqual(
                choose(rows, selective=True), {"review": "near", "match": "near"}
            )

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
        selective = check([trial], selective=True)
        self.assertEqual((selective["right"], selective["absent_called"]), (1, 0))
        self.assertEqual((r["gained"], r["right"], r["absent_called"]), (1, 1, 0))
        trial["right"] = [False, True, False, False]
        self.assertEqual(check([trial])["absent_called"], 1)
