import unittest

from batch_score import decoded, evaluate, prepare
from continuations import choose, observe
from switch_score import changes


def site(index, a=6, b=0, **kwargs):
    row = {
        "names": ["x", "y"],
        "strength": [a, b],
        "from_extension_um": [180, 180],
        "side": "below",
        "source": "fragment",
        "edge": 40,
        "centre": index,
    }
    row.update(kwargs)
    return row


class TestContinuations(unittest.TestCase):
    def test_single_winner_and_no_alternative(self):
        self.assertEqual(choose([site(0)])[0]["guarded"], "x")
        small = site(1, names=["x"], strength=[10], from_extension_um=[0])
        empty = site(2, names=[], strength=[], from_extension_um=[])
        for r in [small, empty, site(3, 5, 5)]:
            self.assertIsNone(choose([r])[0]["review"])
            self.assertIsNone(choose([r])[0]["match"])

    def test_group_boundaries_and_missing_candidate(self):
        rows = [
            site(0, 0, 1),
            site(300, source="x"),
            site(500, side="above"),
            site(600, scroll="other"),
            site(400, names=["u", "v"]),
        ]
        self.assertEqual(choose(rows)[0], choose(rows[:1])[0])

    def test_voting_respects_separation_and_direction(self):
        rows = [site(0, 0, 1), site(128), site(256)]
        self.assertEqual(choose(rows)[0]["review"], "x")
        for option in ({"spacing": 256}, {"radius": 255}, {"past": True}):
            self.assertEqual(choose(rows, **option)[0]["review"], "y")

    def test_tally_is_bounded_and_nonrecursive(self):
        rows = [site(0, 0, 3), site(256, 1, 0), site(512), site(768), site(1024)]
        self.assertEqual(choose(rows)[0]["bonus"], 6)
        tied = choose(rows[:1] + rows[2:3])[0]
        self.assertIsNone(tied["review"])
        self.assertEqual(choose(rows[:3], radius=300)[0]["review"], "y")

    def test_weak_votes_cannot_confirm(self):
        d = choose([site(100, 2, 0), site(400, 4), site(700, 4)])[0]
        self.assertEqual(d["review"], "x")
        self.assertIsNone(d["match"])

    def test_stronger_local_support_for_one_vote(self):
        self.assertEqual(choose([site(0, 2), site(500)])[0]["match"], "x")
        self.assertIsNone(choose([site(0, 1), site(500)])[0]["match"])
        self.assertEqual(choose([site(0, 1), site(500), site(800)])[0]["match"], "x")

    def test_guard_needs_bracketing_and_a_local_lead(self):
        for focus, guard in [
            (site(0, 2), "x"),
            (site(0, 2, 2.1), None),
            (site(0, 2, 1.5), None),
            (site(1000, 2), None),
        ]:
            d = choose([site(-500), focus, site(500)])[1]
            self.assertEqual(d["match"], "x")
            self.assertEqual(d["guarded"], guard)

    def test_guard_rejects_overridden_anchor(self):
        d = choose([site(300, 0, 6), site(0, 5, 4), site(600, 0, 6)])[1]
        self.assertEqual(d["review"], "y")
        self.assertIsNone(d["guarded"])

    def test_reject_duplicate_and_invalid_measurements(self):
        for r in [
            site(0, names=["x", "x"]),
            site(0, from_extension_um=[1, -1]),
            site(0, 1, float("inf")),
            site(0, edge=float("nan")),
            site(0, source=""),
            site(0, side=""),
            site(0, strength=[1]),
        ]:
            with self.assertRaises(ValueError):
                observe(r)
        with self.assertRaises(ValueError):
            choose([site(0), site(0)])
        with self.assertRaises(ValueError):
            choose([site(0)], radius=128)

    def test_namespaces_and_deletion(self):
        trials = [site(i, source="x", right=[True, False]) for i in range(0, 1200, 300)]
        rows, _, labels = prepare(trials, 33)
        sub, _, kept = prepare(trials, 33, remove=True)
        self.assertEqual(labels, kept)
        for full, trimmed in zip(rows, sub, strict=True):
            self.assertNotIn("right", full)
            self.assertNotIn(full["source"], full["names"])
            self.assertLess(set(trimmed["names"]), set(full["names"]))
            self.assertEqual(labels[trimmed["names"][0]], (None, "y"))
        self.assertEqual(decoded(trials, 1), decoded(trials[::-1], 2)[::-1])
        counts = evaluate("test", "example.json", trials)
        self.assertEqual(counts["guarded_correct"], 4)
        self.assertEqual(counts["drop_all"], 0)
        self.assertEqual(counts["drop_one"], 0)

    def test_three_types_of_broken_track(self):
        group = list(map(observe, [site(i) for i in range(6)]))
        for mode, n in [("step", 3), ("island", 2), ("slip", 1)]:
            change = changes(group, 1, mode)
            self.assertEqual(len(change), n)
            self.assertTrue(
                all(k["x"] == "y" and k["y"] == "x" for k in change.values())
            )
