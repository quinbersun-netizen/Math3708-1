"""Regression tests for the severity grid and Scheme A feature shifts."""
import unittest

import numpy as np

from skew_design import FEATURE_PATTERN, SHIFT_FEATURES, prepare_seed, scenarios
from step3 import CACHE, aggregate


class SkewDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(CACHE, allow_pickle=False) as cache:
            cls.data = prepare_seed(cache, 0)
        cls.cases = {case.key: case for case in scenarios(cls.data)}

    def test_controls_and_extreme_allocations(self):
        self.assertEqual(len(self.cases), 10)
        for case in self.cases.values():
            np.testing.assert_array_equal(
                np.sort(np.concatenate(case.indices)),
                np.sort(np.concatenate(self.cases["balanced"].indices)),
            )
            self.assertEqual(sum(row["positive"] for row in case.audit), 228)
            np.testing.assert_array_equal(
                np.concatenate([client.x_val for client in case.clients]), self.data.x[self.data.validation]
            )
        self.assertEqual([row["n"] for row in self.cases["quantity_extreme"].audit], [308, 79, 40, 13])
        self.assertEqual([row["positive"] for row in self.cases["label_extreme"].audit], [5, 40, 74, 109])

    def test_scheme_a_nonparallel_and_linear_in_severity(self):
        np.testing.assert_allclose(FEATURE_PATTERN.mean(axis=0), 0, atol=1e-15)
        self.assertEqual(np.linalg.matrix_rank(FEATURE_PATTERN), 3)
        correlations = np.corrcoef(FEATURE_PATTERN.T)[np.triu_indices(5, 1)]
        self.assertLessEqual(np.abs(correlations).max(), 0.600000000001)
        continuous = [self.data.feature_names.index(name) for name in SHIFT_FEATURES]
        original = self.cases["balanced"]
        for suffix, alpha in (("mild", .5), ("severe", 1), ("extreme", 2)):
            case = self.cases["feature_" + suffix]
            for i, (reference, shifted) in enumerate(zip(original.clients, case.clients, strict=True)):
                expected = np.zeros_like(reference.x_train)
                expected[:, continuous] = alpha * FEATURE_PATTERN[i]
                np.testing.assert_allclose(shifted.x_train - reference.x_train, expected, atol=1e-12)
                np.testing.assert_array_equal(shifted.y_train, reference.y_train)
                np.testing.assert_array_equal(case.indices[i], original.indices[i])

    def test_accuracy_and_loss_gaps_share_disadvantage_direction(self):
        seeds = [42, 43]
        runs = [
            dict(seed=seed, condition=key, method=method, bacc=bacc, auroc=bacc, bacc05=bacc, bce=loss, brier=loss)
            for key in self.cases
            for seed in seeds
            for method, bacc, loss in (
                ("fedavg", .8 if key == "balanced" else .7, .2 if key == "balanced" else .3),
                ("central", .8, .2),
                ("limit", .8, .2),
            )
        ]
        gaps, _, _ = aggregate(runs, seeds)
        for gap in gaps:
            self.assertAlmostEqual(gap["delta_gap"], .1 if gap["condition"] != "balanced" else 0)


if __name__ == "__main__":
    unittest.main()
