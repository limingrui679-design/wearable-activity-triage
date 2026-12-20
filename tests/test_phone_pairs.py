"""Boundary, isolation and selection checks for the phone replacement experiment."""

import unittest

import numpy as np

from activity.phone_pairs import run_folds, select
from activity.phone_screen import decisions, split, uptime
from activity.phone_source import (
    GRID,
    MAX_GAP,
    PHONES,
    G,
    arrival_grid,
    devices,
    eligible,
    reference,
    signals,
    windows,
)


class ClockChecks(unittest.TestCase):
    def test_tied_arrivals(self):
        t, xyz, y = signals(
            np.array([1, 1, 2]), np.arange(9).reshape(3, 3), np.array([1, 2, 2])
        )
        self.assertEqual(t.tolist(), [1, 2])
        np.testing.assert_allclose(xyz[0], [1.5, 2.5, 3.5])
        self.assertEqual(y.tolist(), [0, 2])
        with self.assertRaises(ValueError):
            signals(t[::-1], xyz, y)

    def test_no_extrapolation_or_label_crossing(self):
        def check(t, y):
            return windows(t, np.ones((len(t), 3)) * G, y, np.array([0]), np.array([1]))

        y = np.ones(128, int)
        idx, gap, x = check(GRID, y)
        self.assertEqual((idx, gap), ([0], [20]))
        np.testing.assert_allclose(x, np.ones((1, 128, 3)))
        for t in (GRID[:-1], GRID[1:], np.delete(GRID, np.arange(2, 12))):
            self.assertEqual(check(t, np.ones(len(t), int))[0], [])
        # A conflicting sample just outside the bin still determines interpolation.
        self.assertEqual(check(np.r_[-1, GRID[1:]], np.r_[2, y[1:]])[0], [])
        self.assertEqual(check(np.delete(GRID, np.arange(2, 11)), y[:-9])[1], [MAX_GAP])

    def test_fractional_clock_coverage(self):
        row = arrival_grid({PHONES[0]: GRID, PHONES[2]: GRID[1:]}, 0)[0]
        self.assertEqual(row, [20, 0, 201, 0, 0, 0, 0, 0])
        rows = [[0, p, *row] for p in range(9)]
        # A single active phone cannot create a reference opportunity.
        rows += [[0, 1, 201, 0, 0, 0, 0, 0, 0, 0]]
        x = np.array(rows)
        np.testing.assert_array_equal(
            uptime(x, 0, 100, 0), np.tile([1, 0, 0, 0], (9, 1))
        )
        x[:, 3::2] = 50
        np.testing.assert_array_equal(
            uptime(x, 0, 100, 0), np.tile([1, 0, 0, 0], (9, 1))
        )

    def test_independent_masks(self):
        for p in range(16):
            self.assertFalse(set(devices(p)) & set(devices(p ^ 15)))
            self.assertEqual(set(devices(p)) | set(devices(p ^ 15)), set(PHONES))
        self.assertFalse(eligible({"s3_1": 2, "s3_2": 2}, 16))
        self.assertFalse(eligible({"s3_1": 1, "nexus4_1": 0}, 0))
        a = {
            p: (np.array([10]), None, np.array([1 + i % 2]))
            for i, p in enumerate(PHONES)
        }
        _, labels, masks = reference(a, 0)
        self.assertEqual(dict(zip(labels, masks, strict=True)), {1: 1, 2: 1 << 15})


class BlindSelection(unittest.TestCase):
    def test_partition(self):
        for who in range(9):
            train, probe = split(who)
            self.assertEqual(len(set(map(tuple, train))), 70)
            for a, b in zip(train, probe, strict=True):
                self.assertEqual(set(a) | set(b), set(range(9)) - {who})
                self.assertFalse(set(a) & set(b))

    def test_held_person_and_unseen_phones(self):
        tables = np.zeros((16, 9, 4, 4))
        tables[:, :, :, 0] = 1
        tables[:, :, 0, 2] = 0.1
        old = run_folds(tables)[0]
        tables[0, 0, 1, 3] = 1
        tables[15, :, 2, 3] = 1
        tables[15, 0, 0, 2] = 0.25
        new = run_folds(tables)[0]
        for policy in ("answered", "opportunity"):
            for k in ("_family", "_method"):
                self.assertEqual(old[policy + k], new[policy + k])
            self.assertAlmostEqual(new[policy + "_correct"], 0.25)

    def test_missing_is_not_correct(self):
        d = np.array([[0.0, 0.0, 0.1, 0.1, 0.8, 0.8, 1.0, 1.0]])
        c = np.array([[0.0, 0.0, 0.1, 0.0, 0.5, 0.0, 0.4, 0.0]])
        clocks = np.array([[1.0, 1.0, 0.01, 0.01, 0.1, 0.1, 0.9, 0.9]])
        self.assertEqual(select(d, c, "answered"), 2)
        self.assertEqual(select(d, c, "opportunity"), 4)
        self.assertEqual(decisions(d, c, clocks).tolist(), [[2, 4, 6, 1]])
        with self.assertRaises(ValueError):
            select(d, d + 1, "answered")
        with self.assertRaises(ValueError):
            decisions(d, c, clocks + 1)
        with self.assertRaises(ValueError):
            decisions(d * 0, c * 0, clocks)
