"""Metrics and paired record-level bootstrap for repeated held-out predictions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TestFold:
    seed: int
    ids: np.ndarray
    site: np.ndarray
    y: np.ndarray
    probability: np.ndarray  # method × record
    predicted: np.ndarray    # method × record


def draw_weights(folds, replicates, random_seed):
    """Resample unique records within hospital/label strata, sharing weights across folds."""
    ids = np.concatenate([fold.ids for fold in folds])
    sites = np.concatenate([fold.site for fold in folds])
    labels = np.concatenate([fold.y for fold in folds])
    unique, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    if not (np.array_equal(sites, sites[first][inverse]) and np.array_equal(labels, labels[first][inverse])):
        raise ValueError("Repeated record ID has inconsistent hospital or label")
    strata = [(site, label) for site, label in sorted(set(zip(sites, labels)))]
    groups = [np.flatnonzero((sites[first] == site) & (labels[first] == label)) for site, label in strata]
    boundaries = np.cumsum([len(fold.ids) for fold in folds])[:-1]
    fold_indices = np.split(inverse, boundaries)
    requirements = [
        indices[(fold.site == site) & (fold.y == label)]
        for fold, indices in zip(folds, fold_indices, strict=True) for site, label in strata
        if np.any((fold.site == site) & (fold.y == label))
    ]

    rng = np.random.default_rng(random_seed)
    accepted, rejected, n = [], 0, 0
    while n < replicates:
        # Exclude only draws in which a class present in a hospital/fold has zero resampled records.
        remaining = replicates - n
        candidate = np.zeros((remaining, len(unique)), dtype=np.int16)
        for group in groups:
            size = len(group)
            candidate[:, group] = rng.multinomial(size, np.full(size, 1.0 / size), size=remaining)
        valid = np.ones(remaining, dtype=bool)
        for required in requirements:
            valid &= candidate[:, required].sum(axis=1) > 0
        rejected += int((~valid).sum())
        accepted.append(candidate[valid])
        n += int(valid.sum())
    shared = np.concatenate(accepted, axis=0)
    return [shared[:, indices] for indices in fold_indices], rejected


def weighted_auc(y, probabilities, weights, positive, negative):
    """Weighted pair concordance with ties receiving half credit."""
    order = np.argsort(probabilities, kind="stable")
    score = probabilities[order]
    starts = np.r_[0, np.flatnonzero(np.diff(score) != 0) + 1]
    ordered_weights = weights[:, order]
    pos = np.add.reduceat(ordered_weights * y[order], starts, axis=1)
    neg = np.add.reduceat(ordered_weights * (1 - y[order]), starts, axis=1)
    concordance = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
    return concordance / (positive * negative)


def test_metrics(y, probability, predicted, weights):
    """Return resampled BAcc, AUROC, and Brier, each as draws × methods."""
    n_draws, n_methods = len(weights), len(probability)
    brier = (weights @ ((probability - y) ** 2).T) / weights.sum(axis=1)[:, None]
    if len(np.unique(y)) < 2:
        missing = np.full((n_draws, n_methods), np.nan)
        return dict(bacc=missing, auroc=missing.copy(), brier=brier)

    positive = weights @ y.astype(np.int32)
    negative = weights @ (1 - y).astype(np.int32)
    if np.any((positive == 0) | (negative == 0)):
        raise ValueError("A resampling draw dropped a class required for BAcc and AUROC")
    tpr = (weights @ (predicted * y).astype(np.int32).T) / positive[:, None]
    tnr = (weights @ ((1 - predicted) * (1 - y)).astype(np.int32).T) / negative[:, None]
    auc = np.column_stack([weighted_auc(y, scores, weights, positive, negative) for scores in probability])
    return dict(bacc=0.5 * (tpr + tnr), auroc=auc, brier=brier)


def evaluate_scope(folds, weights, site):
    """Return per-fold point estimates and resampled metrics on a shared scope."""
    points, draws, counts = [], [], []
    for fold, weight in zip(folds, weights, strict=True):
        selected = np.ones(len(fold.y), dtype=bool) if site is None else fold.site == site
        y = fold.y[selected]
        probability = fold.probability[:, selected]
        predicted = fold.predicted[:, selected]
        point = test_metrics(y, probability, predicted, np.ones((1, len(y)), dtype=np.int16))
        points.append({metric: value[0] for metric, value in point.items()})
        draws.append(test_metrics(y, probability, predicted, weight[:, selected]))
        positive = int(y.sum())
        counts.append((positive, len(y) - positive))
    return points, draws, counts

