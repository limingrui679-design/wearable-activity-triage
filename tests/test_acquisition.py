import unittest
from dataclasses import dataclass

from activity.acquisition import cutoff, fit, rank_key, select
from activity.policy import Window


class AcquisitionTests(unittest.TestCase):
    def test_threshold_keeps_ties_together(self):
        self.assertIsNone(cutoff([1, 1, 1, 2, 3], 20))
        self.assertEqual(cutoff([1, 1, 2, 3, 4], 40), 1)

    def test_router_only_sees_initial_prediction_and_margin(self):
        a = Window(1, 1, 1, 2, 100)
        b = Window(1, 2, 2, 2, 800)
        model = fit({1: a, 2: b}, {1: a._replace(predicted=1), 2: b})
        self.assertLess(rank_key(a, model), rank_key(b, model))

        @dataclass
        class Reading:
            predicted: int
            margin: int

        readings = {1: Reading(2, 100), 2: Reading(2, 800)}
        self.assertEqual(select(readings, model, rank_key(a, model), 50), {1})
        self.assertEqual(select(readings, model, None, 100), {1, 2})
