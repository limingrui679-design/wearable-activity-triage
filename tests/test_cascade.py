import csv
import io
import unittest

from activity.cascade import budget_table, cutoff_for_budget
from activity.policy import Window


class SensorBudgetTests(unittest.TestCase):
    def test_equal_scores_are_never_split(self):
        self.assertEqual(cutoff_for_budget([1, 1, 3, 4], 25), -1)
        self.assertEqual(cutoff_for_budget([1, 1, 3, 4], 50), 1)
        self.assertEqual(cutoff_for_budget([1, 1, 3, 4], 100), 1_000_000)

    def test_decisions_and_equal_resource_comparators(self):
        train = [Window(1, i, 1, 1, i) for i in range(20)]
        acc = {i: Window(3 + i % 2, i, 1, 2 if i < 4 else 1, i) for i in range(20)}
        fused = {
            i: row._replace(predicted=2 if i == 2 or i == 8 else 1)
            for i, row in acc.items()
        }
        reports = budget_table(train, acc, fused)
        result = list(csv.DictReader(io.StringIO(reports["sensor-budget.csv"])))
        people = list(csv.DictReader(io.StringIO(reports["sensor-subject.csv"])))
        for row in result:
            part = [
                p
                for p in people
                if row["calibration_budget_percent"] == p["calibration_budget_percent"]
                and row["policy"] == p["policy"]
            ]
            for field in (
                "windows",
                "correct",
                "gyro_windows",
                "errors_fixed",
                "errors_introduced",
            ):
                self.assertEqual(sum(int(p[field]) for p in part), int(row[field]))
        for smart, hash_rule in zip(result[::2], result[1::2], strict=True):
            self.assertEqual(smart["gyro_windows"], hash_rule["gyro_windows"])
            self.assertEqual(
                int(smart["correct"]),
                16 + int(smart["errors_fixed"]) - int(smart["errors_introduced"]),
            )
        self.assertEqual(result[0]["correct"], "16")
        self.assertEqual(result[-2]["correct"], "18")
        self.assertEqual(result[6]["errors_fixed"], "3")
