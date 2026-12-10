import unittest
from dataclasses import replace

import numpy as np

from step2 import full_batch_gate, load_data
from bootstrap_eval import test_metrics as bootstrap_metrics
from classification import balanced_accuracy, classify
from training import ClientData, Config, fit, gradient, logits


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.clients = []
        for site, count in enumerate((10, 7, 4, 3)):
            x = rng.normal(size=(count + 4, 3))
            y = np.arange(count + 4) % 2
            self.clients.append(ClientData(site, x[:count], y[:count], x[count:], y[count:]))
        self.config = Config(5, 2, 4, 0.15, 0.05, 32)

    def test_balanced_full_batch_gate(self):
        snapshots = full_batch_gate(load_data())
        self.assertEqual(len(snapshots), 5 * 31)
        self.assertLess(max(row["max_param_error"] for row in snapshots), 1e-6)

    def test_gradient_matches_objective(self):
        client = self.clients[0]
        parameters = np.array([0.2, -0.4, 0.3, 1.5])
        x, y = client.x_train, client.y_train
        l2 = self.config.l2

        def objective(theta):
            z = logits(x, theta)
            return (np.logaddexp(0, z) - y * z).mean() + l2 / 2 * np.dot(theta[:-1], theta[:-1])

        delta = np.eye(len(parameters)) * 1e-5
        numeric = [(objective(parameters + row) - objective(parameters - row)) / 2e-5 for row in delta]
        np.testing.assert_allclose(gradient(x, y, parameters, l2), numeric, atol=1e-9)

    def test_minibatch_budget_and_reproducibility(self):
        for method in ("local", "central", "fedavg"):
            result = fit(self.clients, method, self.config)
            for row in result.rounds:
                self.assertEqual(row["steps"], 14 * row["round"])
                self.assertEqual(row["samples"], 48 * row["round"])
            repeat = fit(self.clients, method, self.config)
            np.testing.assert_array_equal(repeat.parameters, result.parameters)
            self.assertEqual(repeat.rounds, result.rounds)

    def test_weighted_full_batch_on_unequal_clients(self):
        config = replace(self.config, local_epochs=1, full_batch=True)
        fed = fit(self.clients, "fedavg", config, keep_trajectory=True)
        central = fit(self.clients, "central", config, keep_trajectory=True)
        np.testing.assert_allclose(fed.trajectory, central.trajectory, atol=1e-14)

    def test_fixed_threshold_boundary_and_single_class(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([np.nextafter(0.5, 0), 0.5, 0.8, 0.3])
        np.testing.assert_array_equal(classify(scores), [0, 1, 1, 0])
        self.assertEqual(balanced_accuracy(labels, scores), 0.5)
        weights = np.array([[1, 1, 1, 1], [3, 2, 1, 1]])
        result = bootstrap_metrics(labels, scores[None, :], weights)
        np.testing.assert_allclose(result["bacc"][:, 0], [0.5, (3 / 4 + 2 / 3) / 2])
        self.assertIsNone(balanced_accuracy([1, 1], [0.1, 0.9]))

    def test_early_stop_returns_best_checkpoint_and_actual_cost(self):
        config = replace(self.config, patience=2, min_delta=100)
        run = fit(self.clients, "central", config, keep_trajectory=True)
        self.assertEqual(run.stop_reason, "validation_plateau")
        self.assertEqual(run.rounds[-1]["round"], 2)
        self.assertEqual(run.rounds[-1]["samples"], 96)
        best = min(run.rounds, key=lambda row: row["val_loss"])["round"]
        self.assertEqual(run.checkpoint_round, best)
        np.testing.assert_array_equal(run.parameters, run.trajectory[best])


    def test_fedavg_uniform_aggregation_and_snapshots(self):
        config = replace(self.config, rounds=1, local_epochs=1, full_batch=True)
        sample = fit(self.clients, "fedavg", config, keep_local_parameters=True)
        equal = fit(self.clients, "fedavg", config, aggregation="uniform",
                    keep_local_parameters=True, keep_trajectory=True)
        self.assertEqual(len(equal.local_parameters), 1)
        endpoints = equal.local_parameters[0]
        np.testing.assert_array_equal(sample.local_parameters[0], endpoints)
        np.testing.assert_allclose(equal.parameters[0], endpoints.mean(axis=0))
        sizes = [len(c.y_train) for c in self.clients]
        np.testing.assert_allclose(sample.parameters[0], np.average(endpoints, axis=0, weights=sizes))
        self.assertFalse(np.allclose(sample.parameters, equal.parameters))
        self.assertEqual(equal.rounds[-1]["samples"], sample.rounds[-1]["samples"])
        self.assertEqual(equal.rounds[-1]["steps"], sample.rounds[-1]["steps"])



if __name__ == "__main__":
    unittest.main()

