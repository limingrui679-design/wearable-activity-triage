"""Guard against participant leakage, repeated denominators and stale output."""

import json
import unittest
from unittest.mock import patch

import experiment as study
import numpy as np


class AdaptationTest(unittest.TestCase):
    def setUp(self):
        self.people = np.repeat(np.arange(24), 5)
        self.split = study.groups(self.people)
        self.y = np.tile(study.CLASSES, 24)

    def test_grouping_ignores_row_order_and_counts(self):
        shifted = np.r_[self.people[::-1], [7, 3, 3]]
        np.testing.assert_array_equal(study.groups(shifted), self.split)
        np.testing.assert_array_equal(np.sort(self.split.ravel()), np.arange(24))
        with self.assertRaises(ValueError):
            study.groups(self.people[self.people != 2])

    def test_fit_never_reads_a_scored_person(self):
        # Encode the synthetic person's ID in a feature so the mock can inspect every fit.
        x = np.c_[self.people, self.y]
        train = np.c_[np.full(5, -1), study.CLASSES]
        seen = []

        def observe(features, labels, query):
            self.assertFalse(set(features[:, 0]) & set(query[:, 0]))
            np.testing.assert_array_equal(features[:, 1], labels)
            seen.append(len(set(features[:, 0]) - {-1}))
            return query[:, 1]

        with patch.object(study, "predict", side_effect=observe):
            table = study.classify(
                (train, study.CLASSES), (self.people, self.y, x), self.split, 0
            )
        self.assertEqual(seen, [0] + [4] * 12)
        out = study.select(table, study.PRIMARY)
        np.testing.assert_array_equal(out, np.ones((3, 24, 5), dtype=int))
        fixed = study.fixed_panel(table, out[0])
        self.assertEqual(fixed["participants"], 20)
        self.assertEqual(fixed["windows"], 100)
        self.assertEqual(fixed["paired"]["local_minus_pool"]["ci95_pp"], [0, 0])
        self.assertEqual(study.sensitivity(table, out[0])["local_beats_source"], 0)

    def test_no_repeated_donor_no_self_evaluation(self):
        for order in ((1, 1, 3, 4, 5, 0), (0, 1, 2, 3, 4, 5)):
            with self.assertRaises(ValueError):
                study.select(None, order)

    def test_person_accuracy_and_activity_recall_have_different_weights(self):
        sizes = np.array([[1] * 5, [3] * 5])
        hits = np.array([[1] * 5, [0] * 5])
        result = study.summary(hits, sizes)
        self.assertEqual(result["mean_person_accuracy_pct"], 50)
        self.assertEqual(result["balanced_recall_pct"], 25)
        with self.assertRaises(ValueError):
            study.summary(hits * 2, sizes)

    def test_published_baselines_and_denominators(self):
        data = json.loads((study.HERE / "results.json").read_text())
        self.assertEqual((data["participants"], data["windows"]), (24, 9829))
        self.assertEqual(sum(data["windows_by_fold"]), 9829)
        self.assertEqual(data["windows_by_activity"], [2655, 1190, 997, 2620, 2367])
        for feature, correct in (("invariant", 5138), ("all", 3628)):
            panel = data["primary"][feature]
            self.assertEqual(panel["source"]["correct"], correct)
            self.assertEqual(panel["source"]["hits"][-1], 0)
            for row in panel.values():
                self.assertEqual(sum(row["hits"]), row["correct"])
                np.testing.assert_allclose(
                    100 * np.asarray(row["hits"]) / data["windows_by_activity"],
                    row["recall_pct"],
                    atol=5.1e-7,
                    rtol=0,
                )
            self.assertEqual(
                data["assignment_sensitivity"][feature]["assignments"], 265
            )
            fixed = data["fixed_panel"][feature]
            self.assertEqual(fixed["calibration_windows"] + fixed["windows"], 9829)


if __name__ == "__main__":
    unittest.main()
