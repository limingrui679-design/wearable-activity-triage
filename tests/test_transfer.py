import unittest

import numpy as np

from activity import prepare, transfer


class TransferTests(unittest.TestCase):
    def test_invariant_features_survive_a_rigid_rotation(self):
        rng = np.random.default_rng(14)
        signal = rng.normal(size=(8, 128, 3)) + [0.4, -1.0, 0.3]
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotated = signal @ rotation
        before, after = prepare.features(signal), prepare.features(rotated)
        np.testing.assert_allclose(before[:, 6:], after[:, 6:], atol=1e-10)
        self.assertGreater(np.max(np.abs(before[:, :3] - after[:, :3])), 0.1)

    def test_external_cohort_contains_all_expected_trials_and_classes(self):
        people, labels, values = transfer.external()
        self.assertEqual(values.shape, (9829, 14))
        self.assertEqual(len(set(people)), 24)
        self.assertEqual(set(labels), set(range(1, 6)))
