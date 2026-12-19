"""Test matched inclusion, denominator weighting and the frozen budget grid."""

import csv
import itertools
import json
import unittest
from unittest.mock import patch

import numpy as np
import study


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.donors = tuple(range(8))
        self.key = np.array(
            list(itertools.product(self.donors, range(1, 6), [1, 2], range(16)))
        )
        self.key[:, 2] += 2 * (self.key[:, 1] - 1)

    def test_enlargement_retains_exact_original_labels(self):
        for order in study.ORDERS:
            ranks = study.ranked_windows(self.key, self.donors, order)

            def collect(group, budget, ranks=ranks):
                return set(study.allocate(ranks, group, budget))

            for count in (1, 2, 4):
                for cost in (40, 80):
                    panel = self.donors[:count]
                    original = collect(panel, cost)
                    deeper = collect(panel, 2 * cost)
                    wider = collect(self.donors[: 2 * count], 2 * cost)
                    self.assertEqual(deeper & wider, original)
                    self.assertEqual(len(original), cost)
                    self.assertEqual(len(wider), len(deeper))
                    self.assertEqual(len(deeper), 2 * cost)
                    self.assertEqual(
                        set(self.key[list(wider - original), 0]),
                        set(self.donors[count : 2 * count]),
                    )
                    for rows in (original, deeper, wider):
                        counts = np.bincount(self.key[list(rows), 1])[1:]
                        np.testing.assert_array_equal(
                            counts, np.full(5, len(rows) // 5)
                        )

    def test_stable_under_row_shuffle(self):
        for method in ("prefix", "hash", "hash_11"):

            def keys(data, method=method):
                ranks = study.ranked_windows(data, self.donors, method)
                return data[study.allocate(ranks, self.donors, 160)]

            np.testing.assert_array_equal(keys(self.key), keys(self.key[::-1]))

    def test_reject_malformed_or_insufficient_panel(self):
        ranks = study.ranked_windows(self.key, self.donors, "hash")
        for panel, n in [
            ((0, 1), 9),
            ((0, 0), 40),
            ((), 80),
            ((0,), 0),
            ((7,), 165),
            ((99,), 40),
        ]:
            with self.assertRaises(ValueError):
                study.allocate(ranks, panel, n)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            study.ranked_windows(
                np.vstack((self.key, self.key[0])), self.donors, "prefix"
            )

    def test_only_donors_enter_fit(self):
        ranks = study.ranked_windows(self.key, self.donors, "hash")
        query = np.array([[8, 1], [9, 2]])
        with patch.object(study.base, "predict", return_value=query[:, 1]) as predict:
            study.local_fit(self.key, self.key, query, [8, 9], (0, 2), 40, ranks)
            train, labels, test = predict.call_args.args
            self.assertEqual(set(train[:, 0]), {0, 2})
            self.assertEqual(len(labels), 40)
            np.testing.assert_array_equal(labels, train[:, 1])
            np.testing.assert_array_equal(test, query)
            with self.assertRaisesRegex(ValueError, "leakage"):
                study.local_fit(self.key, self.key, query, [2, 9], (0, 2), 40, ranks)
            self.assertEqual(predict.call_count, 1)


class ContrastTest(unittest.TestCase):
    def test_person_weight_differs_from_window_weight(self):
        n = np.array([[1] * 5, [3] * 5])
        # One method gains a hit on the smaller person, loses one on the larger.
        change = np.array([[[1] * 5, [-1] * 5], [[0] * 5, [0] * 5]])
        draws = np.array([[0, 1], [1, 0]])
        result = study.paired(change, n, draws)
        self.assertAlmostEqual(result["mean_person_delta_pp"], 100 / 6, places=6)
        self.assertEqual(result["recall_delta_pp"], [0] * 5)
        self.assertEqual(result["pairs_improved"], 1)
        self.assertEqual(result["pairs_tied"], 1)
        self.assertEqual(result["conditional_ci95_pp"], [16.666667, 16.666667])

    def test_all_masks_once_within_each_condition(self):
        with (study.HERE / "panels.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = {(r["order"], int(r["budget"]), int(r["donor_mask"])) for r in rows}
        self.assertEqual(len(rows), 1707)
        self.assertEqual(len(keys), len(rows))
        for order in study.ORDERS + study.REPEATS:
            for cost in study.BUDGETS:
                expected = set()
                if order in study.ORDERS or cost == 160:
                    sizes = study.SIZES if order in study.ORDERS else (4, 8)
                    expected = {m for m in range(1, 256) if m.bit_count() in sizes}
                self.assertEqual(
                    {m for o, c, m in keys if o == order and c == cost}, expected
                )

    def test_conditional_comparisons_keep_reversals(self):
        payload = json.loads((study.HERE / "results.json").read_text())
        self.assertEqual(payload["held_out_people"], 16)
        self.assertEqual(payload["held_out_windows"], 6539)
        for name, count in (("hash", 59), ("prefix", 22)):
            results = payload["selection"][name]
            self.assertEqual(
                [r["nested_pairs"] for r in results["expansions"]], [56, 420, 70] * 2
            )
            for r in results["expansions"]:
                total = r["more_people_minus_initial"]["mean_person_delta_pp"]
                extra = r["more_windows_minus_initial"]["mean_person_delta_pp"]
                gain = r["more_people_minus_more_windows"]["mean_person_delta_pp"]
                self.assertAlmostEqual(total - extra, gain, delta=1.51e-6)
            primary = results["expansions"][-1]["more_people_minus_more_windows"]
            self.assertEqual(primary["pairs_improved"], count)
        sensitivity = payload["window_sensitivity_8_vs_4_at_160"]
        self.assertEqual(len(sensitivity["order_delta_pp"]), 16)
        self.assertAlmostEqual(
            np.mean(sensitivity["order_delta_pp"]),
            sensitivity["average_over_orders"]["mean_person_delta_pp"],
            delta=1.01e-6,
        )


if __name__ == "__main__":
    unittest.main()
