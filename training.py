"""Shared NumPy logistic regression for local, pooled, and FedAvg training."""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class ClientData:
    client: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray


@dataclass(frozen=True)
class Config:
    rounds: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    l2: float
    seed: int
    full_batch: bool = False
    patience: int | None = None
    min_delta: float = 0.0

    def __post_init__(self):
        for value in (self.rounds, self.local_epochs, self.batch_size):
            if not isinstance(value, int) or value < 1:
                raise ValueError("Rounds, local epochs and batch size must be positive integers")
        values = (self.learning_rate, self.l2, self.min_delta)
        if not np.isfinite(values).all() or self.learning_rate <= 0 or min(values) < 0:
            raise ValueError("Invalid learning rate, regularization, or minimum improvement")
        if self.patience is not None and self.patience < 1:
            raise ValueError("Patience must be positive")


@dataclass
class Budget:
    steps: int = 0
    samples: int = 0


@dataclass(frozen=True)
class Threshold:
    cutoff: float
    balanced_accuracy: float | None
    positive: int
    negative: int


@dataclass
class FitResult:
    parameters: np.ndarray
    thresholds: dict[int | str, Threshold]
    rounds: list[dict]
    checkpoint_round: int
    stop_reason: str
    trajectory: list[np.ndarray] = field(default_factory=list)
    local_parameters: list[np.ndarray] = field(default_factory=list)


def logits(x, parameters):
    return x @ parameters[:-1] + parameters[-1]


def sigmoid(z):
    # logaddexp avoids overflow for either sign.
    return np.exp(-np.logaddexp(0, -z))


def gradient(x, y, parameters, l2):
    residual = sigmoid(logits(x, parameters)) - y
    weights = x.T @ residual / len(y) + l2 * parameters[:-1]
    return np.r_[weights, residual.mean()]


def predict_probability(x, parameters):
    return sigmoid(logits(x, parameters))


def choose_threshold(probability, y):
    """Maximize validation BAcc. Ties go closest to 0.5, then to the lower threshold."""
    probability = np.asarray(probability, dtype=np.float64)
    y = np.asarray(y)
    if (probability.ndim != 1 or probability.shape != y.shape or not len(y)
            or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1))
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("Threshold selection needs paired binary labels and finite probabilities")
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return Threshold(0.5, None, positive, negative)

    # For p >= cutoff, classifications can change only at an observed probability.
    cutoffs = np.unique(np.r_[0.5, probability, np.nextafter(probability.max(), np.inf)])
    prediction = probability[None, :] >= cutoffs[:, None]
    true_positive = prediction[:, y == 1].sum(axis=1)
    true_negative = (~prediction[:, y == 0]).sum(axis=1)
    scores = true_positive * negative + true_negative * positive
    tied = cutoffs[scores == scores.max()]
    cutoff = tied[np.argmin(np.abs(tied - 0.5))]
    return Threshold(float(cutoff), float(scores.max() / (2 * positive * negative)), positive, negative)


def batch_lengths(n, size):
    complete, tail = divmod(n, size)
    return [size] * complete + ([tail] if tail else [])


def sgd_epoch(x, y, parameters, sizes, config, rng, budget):
    order = rng.permutation(len(y)) if len(sizes) > 1 else np.arange(len(y))
    offset = 0
    for size in sizes:
        batch = order[offset:offset + size]
        parameters -= config.learning_rate * gradient(x[batch], y[batch], parameters, config.l2)
        budget.steps += 1
        budget.samples += len(batch)
        offset += size
    if offset != len(y):
        raise RuntimeError("An epoch must process each sample exactly once")


def fed_cosines(clients, parameters):
    gradients = [gradient(c.x_train, c.y_train, parameters, 0.0) for c in clients]
    values = {}
    for i, j in combinations(range(len(clients)), 2):
        a, b = gradients[i], gradients[j]
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        key = f"{clients[i].client}-{clients[j].client}"
        values[key] = float(np.clip(a @ b / norm, -1, 1)) if norm else None
    return values


def validate_clients(clients):
    if not clients or len({c.client for c in clients}) != len(clients):
        raise ValueError("Provide at least one client with unique client IDs")
    widths = set()
    for client in clients:
        for x, y in ((client.x_train, client.y_train), (client.x_val, client.y_val)):
            if (x.ndim != 2 or y.ndim != 1 or not x.shape[0] or not x.shape[1] or len(x) != len(y)
                    or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()):
                raise ValueError(f"Client {client.client} has invalid feature or label arrays")
            widths.add(x.shape[1])
    if len(widths) != 1:
        raise ValueError("All clients must share the same feature width")
    return widths.pop()


def validation_logits(clients, parameters):
    return [logits(client.x_val, theta) for client, theta in zip(clients, parameters)]


def fit(clients, method, config, *, initial=None, keep_trajectory=False,
        aggregation="sample", keep_local_parameters=False):
    """Train a method with no access to test data. Pass clients in a stable order."""
    clients = tuple(clients)
    width = validate_clients(clients)
    if method not in ("local", "central", "fedavg"):
        raise ValueError(f"Unknown training method: {method}")
    if aggregation not in ("sample", "uniform") or (aggregation == "uniform" and method != "fedavg"):
        raise ValueError("Uniform aggregation is only available for FedAvg")
    if keep_local_parameters and method != "fedavg":
        raise ValueError("Local parameter snapshots are only available for FedAvg")
    if config.patience is not None and method != "central":
        raise ValueError("Validation-based early stopping is reserved for the pooled reference")

    initial = np.zeros(width + 1) if initial is None else np.asarray(initial, dtype=np.float64)
    if initial.shape != (width + 1,) or not np.isfinite(initial).all():
        raise ValueError("Initial parameters must be finite and include one bias")
    parameters = np.repeat(initial[None, :], len(clients) if method == "local" else 1, axis=0)
    budget = Budget()
    n = np.array([len(c.y_train) for c in clients])
    weights = n / n.sum() if aggregation == "sample" else np.full(len(n), 1 / len(n))
    rngs = [np.random.default_rng(sequence) for sequence in np.random.SeedSequence(config.seed).spawn(len(clients) + 1)]
    local_sizes = [[int(count)] if config.full_batch else batch_lengths(int(count), config.batch_size) for count in n]
    pooled_sizes = [int(n.sum())] if config.full_batch else [size for sizes in local_sizes for size in sizes]
    if method == "central":
        pooled_x = np.concatenate([c.x_train for c in clients])
        pooled_y = np.concatenate([c.y_train for c in clients])

    def validation(parameters):
        per_client = parameters if method == "local" else np.repeat(parameters, len(clients), axis=0)
        scores = validation_logits(clients, per_client)
        loss = sum(np.sum(np.logaddexp(0, z) - c.y_val * z) for c, z in zip(clients, scores))
        return float(loss / sum(len(c.y_val) for c in clients)), scores

    history = []
    trajectory = [parameters.copy()] if keep_trajectory else []
    local_parameters = []
    best_loss, _ = validation(parameters)
    best_round, best = 0, parameters.copy()
    plateau_loss, plateau_round = best_loss, 0
    history.append(dict(round=0, steps=0, samples=0, equivalent_epochs=0.0,
                        val_loss=best_loss, parameter_norm=float(np.linalg.norm(parameters)),
                        client_diagnostics=[], mean_cosine=None, cosines={}))
    stop = "fixed_budget" if config.patience is None else "round_cap"

    for round_number in range(1, config.rounds + 1):
        cosines = fed_cosines(clients, parameters[0]) if method == "fedavg" else {}
        diagnostics = []
        if method == "central":
            for _ in range(config.local_epochs):
                sizes = rngs[-1].permutation(pooled_sizes)
                sgd_epoch(pooled_x, pooled_y, parameters[0], sizes, config, rngs[-1], budget)
        else:
            local = parameters.copy() if method == "local" else np.repeat(parameters, len(clients), axis=0)
            for i, client in enumerate(clients):
                before = Budget(budget.steps, budget.samples)
                for _ in range(config.local_epochs):
                    sgd_epoch(client.x_train, client.y_train, local[i], local_sizes[i], config, rngs[i], budget)
                diagnostics.append(dict(client=client.client, steps=budget.steps - before.steps,
                                        samples=budget.samples - before.samples,
                                        norm=float(np.linalg.norm(local[i]))))
            if keep_local_parameters:
                local_parameters.append(local.copy())
            parameters = local if method == "local" else (weights @ local)[None, :]

        val_loss, _ = validation(parameters)
        if not np.isfinite(parameters).all() or not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite training result at round {round_number}")
        present = [value for value in cosines.values() if value is not None]
        history.append(dict(round=round_number, steps=budget.steps, samples=budget.samples,
                            equivalent_epochs=float(budget.samples / n.sum()), val_loss=val_loss,
                            parameter_norm=float(np.linalg.norm(parameters)), client_diagnostics=diagnostics,
                            mean_cosine=float(np.mean(present)) if present else None, cosines=cosines))
        if keep_trajectory:
            trajectory.append(parameters.copy())
        if config.patience is not None:
            if val_loss < best_loss:
                best_loss, best_round, best = val_loss, round_number, parameters.copy()
            if val_loss < plateau_loss - config.min_delta:
                plateau_loss, plateau_round = val_loss, round_number
            if round_number - plateau_round >= config.patience:
                stop = "validation_plateau"
                break

    if config.patience is None:
        best_round, best = history[-1]["round"], parameters
    _, scores = validation(best)
    groups = (zip((c.client for c in clients), scores, (c.y_val for c in clients)) if method == "local"
              else [("pooled", np.concatenate(scores), np.concatenate([c.y_val for c in clients]))])
    thresholds = {key: choose_threshold(sigmoid(z), y) for key, z, y in groups}
    return FitResult(best, thresholds, history, best_round, stop, trajectory, local_parameters)

