import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from activity.model import (
    CLASSES,
    MODELS,
    PREDICTION_FIELDS,
    check_file,
    evaluate,
    metrics,
    participant_folds,
    predict,
    read_features,
    save_file,
)


class ActivityModelTests(unittest.TestCase):
    def setUp(self):
        self.subjects = np.repeat([1, 3, 5, 7, 8, 11], 12)
        self.labels = np.tile(np.repeat(CLASSES, 2), 6)
        rng = np.random.default_rng(7)
        self.values = np.column_stack(
            (
                self.labels + rng.normal(0, 1, len(self.labels)),
                self.labels + rng.normal(0, 0.4, len(self.labels)),
            )
        )
        self.acc = np.array([True, False])

    def test_validation_subjects_are_disjoint_and_exhaustive(self):
        waves = []
        for fit, valid in participant_folds(self.subjects):
            train_ids, valid_ids = set(self.subjects[fit]), set(self.subjects[valid])
            self.assertFalse(train_ids & valid_ids)
            waves.append(sorted(valid_ids))
        self.assertEqual(waves, [[1, 7], [3, 8], [5, 11]])

    def test_majority_tie_break_and_gyro_ablation(self):
        changed = self.values.copy()
        changed[:, 1] = -changed[:, 1]
        for method in ("majority", "acc_centroid", "acc_logistic"):
            a, margin = predict(method, self.values, self.labels, self.values, self.acc)
            b, other_margin = predict(
                method, self.values, self.labels, changed, self.acc
            )
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(margin, other_margin)
            self.assertTrue(((0 <= margin) & (margin <= 1)).all())
            if method == "majority":
                np.testing.assert_array_equal(a, np.ones(len(self.labels)))
                np.testing.assert_array_equal(margin, np.zeros(len(self.labels)))
        with self.assertRaisesRegex(ValueError, "six"):
            predict(
                "majority", self.values[2:10], self.labels[2:10], self.values, self.acc
            )

    def test_each_validation_person_uses_only_other_people_labels(self):
        rng = np.random.default_rng(13)
        test = (np.full(12, 17), self.labels[:12], rng.normal(size=(12, 2)))

        def run(labels):
            return evaluate(
                {"train": (self.subjects, labels, self.values), "test": test}, self.acc
            )

        original = run(self.labels)
        changed = self.labels.copy()
        changed[self.subjects == 1] = 7 - changed[self.subjects == 1]
        revised = run(changed)

        def decisions(result):
            return [
                (r[2], r[4], r[5], r[6])
                for r in result["validation.csv.gz"][1]
                if r[1] == 1
            ]

        self.assertEqual(len(decisions(original)), 12 * len(MODELS))
        self.assertEqual(decisions(original), decisions(revised))
        # Scrambling every official test feature has no effect on training OOF predictions.
        other = evaluate(
            {
                "train": (self.subjects, self.labels, self.values),
                "test": (test[0], test[1][::-1], -100 * test[2]),
            },
            self.acc,
        )
        self.assertEqual(original["validation.csv.gz"], other["validation.csv.gz"])

    def test_multinomial_margins_are_stable_under_training_order(self):
        order = np.random.default_rng(721).permutation(len(self.labels))
        for method in ("acc_logistic", "fused_logistic"):
            classes, margins = predict(
                method, self.values, self.labels, self.values, self.acc
            )
            perm_classes, perm_margins = predict(
                method, self.values[order], self.labels[order], self.values, self.acc
            )
            np.testing.assert_array_equal(classes, perm_classes)
            self.assertEqual(
                [f"{x:.6f}" for x in margins], [f"{x:.6f}" for x in perm_margins]
            )

    def test_prediction_audit_catches_single_last_decimal(self):
        row = ("test", 10, 1106, 6, "acc_logistic", 6, "0.288082")
        changed = (*row[:-1], "0.288083")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "test.csv.gz")
            save_file(file, PREDICTION_FIELDS, [row])
            check_file(file, PREDICTION_FIELDS, [row])
            with self.assertRaisesRegex(
                ValueError, r"margin: stored=0.288082, recomputed=0.288083"
            ):
                check_file(file, PREDICTION_FIELDS, [changed])

    def test_weighted_by_person_and_by_class_have_distinct_denominators(self):
        truth = np.array([1, 2, 3, 4, 5, 6, 6, 6, 6, 6])
        persons = np.array([1] * 6 + [2] * 4)
        guesses = np.array([1, 2, 3, 4, 5, 6, 1, 1, 1, 1])
        _, _, accuracy, person_macro, recall = metrics(persons, truth, guesses)
        self.assertAlmostEqual(accuracy, 0.6)
        self.assertAlmostEqual(person_macro, 0.5)
        self.assertAlmostEqual(recall, (5 + 0.2) / 6)

    def test_ingestion_rejects_subjects_present_in_both_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "data.gz")
            with gzip.open(path, "wt", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    ["split", "subject", "window", "activity", "acc_a", "gyro_a"]
                )
                writer.writerows(
                    [["train", 1, 1, 1, 1.5, 0], ["test", 1, 1, 2, 0.2, 0.3]]
                )
            with self.assertRaisesRegex(ValueError, "overlap"):
                read_features(path)


if __name__ == "__main__":
    unittest.main()
