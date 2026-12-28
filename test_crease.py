import unittest

from continuation_score import cuts
from crease import disposition, triage
from tear import choose, rank


class Scale(unittest.TestCase):
    def test_far_alternatives_and_weak_fibres(self):
        v = [0, 1.5, 1, 0, -1]
        d = [90, 120, 710, 980, 1000]
        self.assertEqual(rank(v, d), (1, None))
        self.assertEqual(rank(v, d, adaptive=True), (0, None))
        items = [
            {"name": str(i), "strength": x, "from_extension_um": y}
            for i, (x, y) in enumerate(zip(v, d, strict=True))
        ]
        for order in (items, items[::-1]):
            self.assertEqual(
                choose(order, adaptive=True), {"review": "0", "match": None}
            )

    def test_confidence_requires_agreement(self):
        d = [90, 290, 710, 980, 1000]
        s = [0, 4.5, 0, 0, 0]
        self.assertEqual(rank(s, d), (1, 1))
        self.assertEqual(rank(s, d, adaptive=True), (0, None))
        for value, accept in [(3.99, None), (4.0, 0)]:
            self.assertEqual(rank([value, 0], [20, 80], adaptive=True), (0, accept))
        self.assertEqual(rank([0, 0], [0, 20], adaptive=True), (None, None))

    def test_adaptation_never_promotes_a_conflict(self):
        for d in (0, 20, 100, 250, 500):
            for s in (0, 2, 3, 4, 5):
                x, y = [s, 4.3, 1], [d, 129, 1024]
                i, j = rank(x, y, adaptive=True)
                if j is not None:
                    self.assertEqual((i, j), rank(x, y))


class PieceReview(unittest.TestCase):
    def test_triage(self):
        self.assertEqual(disposition("join"), "keep")
        self.assertEqual(disposition("likely", 30, 1), "keep")
        self.assertEqual(disposition("likely", 31, 2), "keep")
        self.assertEqual(disposition("likely", 31, 1), "review")
        self.assertEqual(disposition("likely"), "review")
        self.assertEqual(disposition("conflict", 1, 6), "skip")
        with self.assertRaises(ValueError):
            disposition("likely", -1)
        with self.assertRaises(ValueError):
            disposition("likely", 20, float("nan"))

    def test_report(self):
        report = [
            {"decision": "join", "pieces": ["1", "2"]},
            {"decision": "likely", "pieces": ["2", "3"]},
            {"decision": "unsure", "pieces": ["3", "4"]},
        ]
        self.assertEqual(
            triage(report),
            {"keep": [["1", "2"]], "review": [["2", "3"]], "skip": [["3", "4"]]},
        )

    def test_nearby_cuts_stay_separate(self):
        base = {
            "version": "new",
            "set": "T",
            "scroll": "example",
            "answer": "likely",
            "kind": "wrong",
            "hidden": 1,
            "row": {"decision": "likely"},
        }
        cases = [dict(base, sep=46), dict(base, sep=47), dict(base, version="0.6.0")]
        a, b = list(cuts(cases))
        self.assertEqual([a["condition"], b["condition"]], ["closer", "hidden"])
        for item in (a, b):
            self.assertEqual(
                (item["original"], item["review"], item["keep"]), (1, 1, 0)
            )
        with self.assertRaises(ValueError):
            list(cuts([dict(base, row={"decision": "unsure"}, sep=47)]))
