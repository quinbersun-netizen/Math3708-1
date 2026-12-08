"""Construct paired, single-factor training conditions from the Step 1 splits."""
from dataclasses import dataclass

import numpy as np

from training import ClientData

LEVELS = (("mild", "轻度"), ("severe", "重度"), ("extreme", "极度"))
FAMILIES = (("quantity", "数量"), ("label", "标签"), ("feature", "特征"))
CONDITIONS = (("balanced", "均衡基准", "baseline", 0),) + tuple(
    (f"{family}_{level}", f"{name} · {strength}", family, i)
    for family, name in FAMILIES for i, (level, strength) in enumerate(LEVELS, 1)
)
FRACTIONS = {
    1: (0.40, 0.30, 0.20, 0.10),
    2: (0.55, 0.25, 0.15, 0.05),
    3: (0.70, 0.18, 0.09, 0.03),
}
LABEL_MAGNITUDE = {1: 0.15, 2: 0.30, 3: 0.47}
FEATURE_MAGNITUDE = {1: 0.5, 2: 1.0, 3: 2.0}
LABEL_PATTERN = np.array([-1, -1 / 3, 1 / 3, 1])
SHIFT_FEATURES = ("age", "trestbps", "chol", "thalach", "oldpeak")
# Fixed before training. Each feature has the same shift levels but different client directions.
FEATURE_PATTERN = np.array([
    [-3, -3, -3, -1, -1],
    [-1,  1,  3, -3,  1],
    [ 1,  3, -1,  3, -3],
    [ 3, -1,  1,  1,  3],
], dtype=float) / 3


@dataclass(frozen=True)
class SeedData:
    seed: int
    x: np.ndarray
    y: np.ndarray
    source_site: np.ndarray
    record_ids: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    training_by_label: tuple
    feature_names: tuple
    continuous: tuple
    scale: np.ndarray


@dataclass(frozen=True)
class Scenario:
    key: str
    clients: tuple
    indices: tuple
    audit: list


def check(condition, message):
    if not condition:
        raise ValueError(message)


def apportion(quotas, total):
    """Largest remainder rounding with a stable client order for ties."""
    quotas = np.asarray(quotas, dtype=np.float64)
    counts = np.floor(quotas + 1e-12).astype(int)
    remaining = int(total - counts.sum())
    check(0 <= remaining <= len(counts), "Inconsistent integer quota")
    priority = np.argsort(-(quotas - counts), kind="stable")
    counts[priority[:remaining]] += 1
    return counts


def interleave_source_sites(indices, sites, rng):
    # Mix the source hospitals throughout each label stratum, before making client slices.
    groups = [rng.permutation(indices[sites[indices] == site]) for site in np.unique(sites[indices])]
    position = np.concatenate([(np.arange(len(group)) + 0.5) / len(group) for group in groups])
    return np.concatenate(groups)[np.argsort(position, kind="stable")]


def prepare_seed(cache, index):
    seed = int(cache["seeds"][index])
    raw = cache["X_raw"]
    y, source, ids = (cache[key] for key in ("y", "client", "record_id"))
    partition = cache["partition"][index]
    rng = np.random.default_rng(seed)
    training = []
    for label in (0, 1):
        candidates = np.flatnonzero((partition == 0) & (y == label))
        # Select a multiple of four independently of feature values, then interleave source sites.
        selected = rng.permutation(candidates)[:len(candidates) // 4 * 4]
        training.append(interleave_source_sites(selected, source, rng))

    pool = np.sort(np.concatenate(training))
    columns = tuple(str(name) for name in cache["feature_names"])
    continuous = tuple(str(name) for name in cache["scaled_feature_names"])
    numeric_cols = [columns.index(name) for name in continuous]
    means = raw[pool][:, numeric_cols].mean(axis=0)
    std = raw[pool][:, numeric_cols].std(axis=0)
    scale = np.where(std == 0, 1, std)
    x = raw.copy()
    x[:, numeric_cols] = (raw[:, numeric_cols] - means) / scale
    np.testing.assert_allclose(x[pool][:, numeric_cols].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(x[pool][:, numeric_cols].std(axis=0), std != 0, atol=1e-12)

    val = np.flatnonzero(partition == 1)
    test = np.flatnonzero(partition == 2)
    check(len(np.unique(ids)) == len(ids), "Duplicate record identifiers in Step 1")
    check(len(np.unique(np.r_[pool, val, test])) == len(pool) + len(val) + len(test),
          "Training, validation, or test sets overlap")
    return SeedData(seed, x, y, source, ids, val, test, tuple(training), columns, continuous, scale)


def scenarios(data):
    negative, positive = data.training_by_label
    total = len(negative) + len(positive)
    pi = len(positive) / total
    baseline = None
    condition_audit = []
    for key, _, family, level in CONDITIONS:
        fraction = FRACTIONS[level] if family == "quantity" else (0.25,) * 4
        sizes = apportion(np.array(fraction) * total, total)
        target_rate = np.full(4, pi)
        if family == "label":
            target_rate += LABEL_MAGNITUDE[level] * LABEL_PATTERN
        counts = apportion(sizes * target_rate, len(positive))
        negative_counts = sizes - counts
        check(np.all(counts > 0) and np.all(negative_counts > 0), f"{key}: client without both labels")
        check(np.all(np.abs(counts / sizes - target_rate) <= 1 / sizes + 1e-12), f"{key}: integer rate deviation")
        allocation = tuple(np.sort(np.r_[neg, pos]) for neg, pos in zip(
            np.split(negative, np.cumsum(negative_counts)[:-1]),
            np.split(positive, np.cumsum(counts)[:-1]), strict=True
        ))
        np.testing.assert_array_equal(np.sort(np.concatenate(allocation)), np.sort(np.r_[negative, positive]))
        if family == "baseline":
            check(len(set(sizes)) == len(set(counts)) == 1, "Unequal balanced clients")
            baseline = allocation
        if family == "feature":
            for indices, reference in zip(allocation, baseline, strict=True):
                np.testing.assert_array_equal(indices, reference)

        clients, audit = [], []
        alpha = FEATURE_MAGNITUDE[level] if family == "feature" else 0.0
        shifts = alpha * FEATURE_PATTERN
        shift_columns = [data.feature_names.index(name) for name in SHIFT_FEATURES]
        validation_slices = np.array_split(data.validation, 4)
        for site, (indices, shift) in enumerate(zip(allocation, shifts, strict=True)):
            x_train = data.x[indices].copy()
            x_train[:, shift_columns] += shift
            expected = np.zeros(len(data.feature_names))
            expected[shift_columns] = shift
            np.testing.assert_allclose(x_train - data.x[indices], np.broadcast_to(expected, x_train.shape),
                                       rtol=0, atol=1e-12)
            labels = data.y[indices]
            check(len(indices) == sizes[site] and labels.sum() == counts[site], "Actual client quota mismatch")
            validation = validation_slices[site]
            clients.append(ClientData(site, x_train, labels, data.x[validation], data.y[validation]))
            stats = {}
            for name in data.continuous:
                column = x_train[:, data.feature_names.index(name)]
                stats[f"{name}_mean"] = float(column.mean())
                stats[f"{name}_sd"] = float(column.std(ddof=1))
            offsets = {}
            for name, offset in zip(SHIFT_FEATURES, shift, strict=True):
                offsets[f"{name}_shift_sd"] = float(offset)
                offsets[f"{name}_shift_raw"] = float(offset * data.scale[data.continuous.index(name)])
            source_mix = {f"source_client_{i}": int((data.source_site[indices] == i).sum()) for i in range(4)}
            audit.append(dict(seed=data.seed, condition=key, client=site, n=len(indices),
                              positive=int(labels.sum()), negative=len(indices) - int(labels.sum()),
                              positive_rate=float(labels.mean()), target_rate=float(target_rate[site]),
                              target_share=float(fraction[site]), feature_alpha_sd=alpha,
                              **offsets, **source_mix, **stats))
        np.testing.assert_array_equal(np.concatenate([c.x_val for c in clients]), data.x[data.validation])
        np.testing.assert_array_equal(np.concatenate([c.y_val for c in clients]), data.y[data.validation])
        condition_audit.append(Scenario(key, tuple(clients), allocation, audit))
    return condition_audit

