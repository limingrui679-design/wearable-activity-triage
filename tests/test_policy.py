import csv
import gzip
import io
import tempfile
import unittest
from pathlib import Path

from activity.policy import (
    ALL_MODELS,
    Window,
    choose_threshold,
    hash_order,
    margin_units,
    metrics,
    read_predictions,
    run,
    source_labels,
)


def gz_csv(path, columns, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns.split(","))
        w.writerows(rows)


def parse(text):
    return list(csv.DictReader(io.StringIO(text)))


class ReviewPolicyTests(unittest.TestCase):
    def test_threshold_includes_all_ties_and_is_largest_feasible_value(self):
        margins = [9] * 8 + [5, 5, 0]
        cutoff = choose_threshold(margins)
        self.assertEqual(cutoff, 5)
        self.assertEqual(sum(x >= cutoff for x in margins), 10)
        self.assertLess(sum(x >= cutoff + 1 for x in margins) * 10, 9 * len(margins))
        self.assertEqual(choose_threshold([300] * 7), 300)
        self.assertEqual(choose_threshold([0, 1]), 0)

    def test_fixed_point_margin_distinguishes_adjacent_published_values(self):
        self.assertEqual(margin_units("0.000001"), 1)
        self.assertEqual(margin_units("1.000000"), 1000000)
        with self.assertRaisesRegex(ValueError, "margin"):
            margin_units("1.000001")

    def test_counts_and_empty_rates(self):
        a = Window(2, 1, 4, 5, 9)
        b = Window(2, 2, 4, 4, 5)
        c = Window(3, 3, 6, 6, 0)
        result = metrics([a, b, c], {2, 3})
        self.assertEqual(result["errors_in_review"], 1)
        self.assertEqual(result["retained_error_rate"], "0.00000000")
        self.assertEqual(result["fraction_errors_in_review"], "1.00000000")
        self.assertEqual(result["sit_stand_swaps_all"], 1)
        self.assertEqual(result["sit_stand_swaps_retained"], 0)
        self.assertEqual(metrics([a], set())["retained_error_rate"], "")
        self.assertEqual(metrics([b], {2})["fraction_errors_in_review"], "")

    def test_hash_order_is_invariant_to_labels_predictions_margins_and_input_order(
        self,
    ):
        rows = [Window(1, i, 5, 4, i) for i in range(1, 12)]
        changed = [r._replace(actual=2, predicted=2, margin=0) for r in reversed(rows)]
        self.assertEqual(hash_order(rows), hash_order(changed))

    def test_subject_leak_and_window_misattribution_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            gz_csv(
                tmp / "features.csv.gz",
                "split,subject,window,activity",
                [("train", 1, 1, 4), ("test", 1, 1, 4)],
            )
            with self.assertRaisesRegex(ValueError, "participant overlap"):
                source_labels(tmp)
            gz_csv(
                tmp / "p.gz",
                "split,subject,window,activity,model,prediction,margin",
                [("test", 3, 1, 4, "acc_logistic", 4, "0.000000")],
            )
            with self.assertRaisesRegex(ValueError, "attribution"):
                read_predictions(tmp / "p.gz", "test", {1: (2, 4)})

    def test_whole_workflow_and_edited_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = []
            for split, base, name in (
                ("train", 1, "validation"),
                ("test", 10, "predictions"),
            ):
                preds = []
                for i in range(1, 12):
                    subject = base + (i % 2)
                    truth = 4 if i % 2 else 5
                    data.append((split, subject, i, truth))
                    for model in sorted(ALL_MODELS):
                        margin = 0.9 if i < 10 else 0.1 if i == 10 else 0.0
                        pred = 5 if truth == 4 else 4
                        preds.append(
                            (split, subject, i, truth, model, pred, f"{margin:.6f}")
                        )
                gz_csv(
                    tmp / f"{name}.csv.gz",
                    "split,subject,window,activity,model,prediction,margin",
                    preds,
                )
            gz_csv(tmp / "features.csv.gz", "split,subject,window,activity", data)
            run(tmp, tmp, write=True)
            run(tmp, tmp)
            rows = parse((tmp / "policy.csv").read_text())
            for model in ("acc_logistic", "fused_logistic"):
                by_policy = {r["policy"]: r for r in rows if r["model"] == model}
                margin = by_policy["validation_margin"]
                self.assertEqual(margin["threshold"], "0.100000")
                self.assertEqual(margin["validation_retained"], "10")
                self.assertEqual(margin["retained"], "10")
                self.assertEqual(by_policy["hash_matched_coverage"]["retained"], "10")
                participants = parse((tmp / "subject-policy.csv").read_text())
                by_person = {
                    (r["subject"], r["policy"]): r["reviewed"]
                    for r in participants
                    if r["model"] == model
                }
                for subject in ("10", "11"):
                    self.assertEqual(
                        by_person[subject, "hash_matched_subject"],
                        by_person[subject, "validation_margin"],
                    )
                for filename in ("activity-policy.csv", "subject-policy.csv"):
                    groups = [
                        r
                        for r in parse((tmp / filename).read_text())
                        if r["model"] == model and r["policy"] == "validation_margin"
                    ]
                    for field in (
                        "retained",
                        "reviewed",
                        "errors_all",
                        "errors_in_review",
                    ):
                        self.assertEqual(
                            sum(int(r[field]) for r in groups), int(margin[field])
                        )
            with (tmp / "policy.csv").open("a") as f:
                f.write("modified")
            with self.assertRaisesRegex(ValueError, "published output differs"):
                run(tmp, tmp)
