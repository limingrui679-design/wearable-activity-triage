import itertools
import unittest
from fractions import Fraction

from activity.matched import compare
from activity.policy import Window


class MatchedControlTests(unittest.TestCase):
    def test_agrees_with_all_permitted_draws_including_negative_net_changes(self):
        # Two people with different quotas, unequal window counts and 3 activity strata.
        groups = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        rows = {
            i: Window(1 if i < 6 else 2, i, 1, 1 if i < 4 else 2, 0)
            for i in range(1, 10)
        }
        outcomes = dict(enumerate([1, 0, -1, 1, -1, 1, 1, 0, -1], start=1))
        selected = {1, 4, 5, 6, 9}
        summary, people, details = compare(rows, outcomes, selected, {})
        possibilities = [
            list(itertools.combinations(g, len(set(g) & selected))) for g in groups
        ]
        scores = [
            sum(outcomes[i] for block in subset for i in block)
            for subset in itertools.product(*possibilities)
        ]
        self.assertAlmostEqual(
            float(summary["matched_expected"]), sum(scores) / len(scores)
        )
        self.assertEqual(summary["observed"], sum(outcomes[i] for i in selected))
        self.assertEqual([r["selected"] for r in details], [1, 2, 2])
        self.assertEqual(summary["subjects_positive"], 1)
        self.assertEqual(summary["subjects_negative"], 1)
        paired = [Fraction(100, 5), Fraction(-50, 4)]
        self.assertEqual(
            float(summary["macro_advantage_per_100_windows"]), float(sum(paired) / 2)
        )
        self.assertEqual(float(summary["omit_one_min"]), float(min(paired)))
        self.assertEqual(float(summary["omit_one_max"]), float(max(paired)))
        self.assertEqual(sum(p["windows"] for p in people), 9)

    def test_full_and_empty_quotas_produce_exact_ties(self):
        rows = {i: Window(i % 2, i, 6, 2, 0) for i in range(6)}
        outcomes = {i: i % 3 - 1 for i in rows}
        for selected in (set(), set(rows)):
            summary, _, _ = compare(rows, outcomes, selected, {})
            self.assertEqual(summary["subjects_tied"], 2)
            self.assertEqual(summary["macro_advantage_per_100_windows"], "0.00000000")

    def test_rejects_unpaired_ids(self):
        rows = {4: Window(1, 4, 1, 1, 0)}
        with self.assertRaisesRegex(ValueError, "unaligned"):
            compare(rows, {4: 0}, {5}, {})
        with self.assertRaisesRegex(ValueError, "unaligned"):
            compare(rows, {5: 0}, set(), {})
