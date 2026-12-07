"""Reproduce the Step 1 audit, fixed splits, and feature preprocessing."""
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "uci"
OUT = ROOT / "data" / "step1"
REPORT = ROOT / "progress.html"
SEEDS = (42, 43, 44, 45, 46)
PARTS = ("train", "validation", "test")
SITES = (
    ("cleveland", "Cleveland", 303, 303, (199, 104), "2d91a8ff69cfd9616aa47b59d6f843db"),
    ("hungarian", "Hungarian", 294, 261, (172, 89), "22e96bee155b5973568101c93b3705f6"),
    ("switzerland", "Switzerland", 123, 46, (30, 16), "9a87f7577310b3917730d06ba9349e20"),
    ("va", "Long Beach VA", 200, 130, (85, 45), "4249d03ca7711e84f4444768c9426170"),
)
COLUMNS = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "target",
)
CONTINUOUS = {
    "age": ("年龄", "岁"),
    "trestbps": ("静息血压", "mmHg"),
    "chol": ("血清胆固醇", "mg/dL"),
    "thalach": ("最大心率", "次/分"),
    "oldpeak": ("运动诱发 ST 段压低", "原始单位"),
}
FEATURES = (
    "age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak",
    "cp_2", "cp_3", "cp_4", "restecg_1", "restecg_2",
)
CONT_INDEX = [FEATURES.index(name) for name in CONTINUOUS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_cohort():
    records, hospitals, missing_audit = [], [], []
    for site_id, (key, name, raw_expected, n_expected, default, checksum) in enumerate(SITES):
        filename = f"processed.{key}.data"
        data = (RAW / filename).read_bytes()
        require(hashlib.md5(data).hexdigest() == checksum, f"{filename}: checksum mismatch")
        missing = np.zeros(len(COLUMNS), dtype=int)
        first = len(records)
        n_raw = 0
        for row_number, row in enumerate(csv.reader(io.StringIO(data.decode("ascii"))), 1):
            if not row or all(not cell.strip() for cell in row):
                continue
            n_raw += 1
            require(len(row) == len(COLUMNS), f"{filename}:{row_number}: bad width")
            mask = [cell.strip() in ("", "?") for cell in row]
            missing += mask
            if any(mask[:10]) or mask[-1]:
                continue
            inputs = tuple(float(cell) for cell in row[:10])
            age, sex, cp, bp, chol, fbs, ecg, hr, exang, oldpeak = inputs
            require(cp in (1, 2, 3, 4) and ecg in (0, 1, 2), "Unexpected category")
            require(all(flag in (0, 1) for flag in (sex, fbs, exang)), "Unexpected binary feature")
            target = float(row[-1])
            require(target in (0, 1, 2, 3, 4), "Unexpected disease label")
            features = (age, sex, bp, chol, fbs, hr, exang, oldpeak)
            dummies = tuple(int(cp == c) for c in (2, 3, 4)) + tuple(int(ecg == c) for c in (1, 2))
            records.append((f"{key}:{row_number}", site_id, int(target > 0), *features, *dummies))

        n = len(records) - first
        require((n_raw, n) == (raw_expected, n_expected), f"{name}: FLamby cohort count mismatch")
        labels = [record[2] for record in records[first:]]
        hospitals.append(dict(
            id=site_id, name=name, raw=n_raw, n=n, excluded=n_raw - n,
            positive=sum(labels), negative=n - sum(labels), default=list(default),
            zero_chol=sum(record[3 + FEATURES.index("chol")] == 0 for record in records[first:]),
        ))
        missing_audit.extend((site_id, name, field, int(count), field not in ("slope", "ca", "thal"))
                             for field, count in zip(COLUMNS, missing))
    return records, hospitals, missing_audit


def split_sizes(n):
    quotas = np.array([0.6, 0.2, 0.2]) * n
    counts = np.floor(quotas).astype(int)
    priority = np.argsort(-(quotas - counts), kind="stable")
    counts[priority[:n - counts.sum()]] += 1
    return counts


def hospital_split(indices, labels, rng):
    n_train, n_val, n_test = split_sizes(len(indices))
    counts = np.bincount(labels[indices], minlength=2)
    # A solitary class member cannot occur in all three partitions.
    if min(counts) == 1:
        rare = indices[labels[indices] == np.argmin(counts)]
        common = rng.permutation(indices[labels[indices] != np.argmin(counts)])
        return (np.r_[rare, common[:n_train - 1]],
                common[n_train - 1:n_train - 1 + n_val],
                common[n_train - 1 + n_val:])

    train, held_out = train_test_split(indices, train_size=int(n_train),
                                       stratify=labels[indices], random_state=rng)
    val, test = train_test_split(held_out, test_size=int(n_test),
                                 stratify=labels[held_out], random_state=rng)
    return train, val, test


def fixed_splits(features, labels, sites, ids):
    groups = defaultdict(list)
    for index, row in enumerate(features):
        groups[tuple(row)].append(index)
    repeated = [group for group in groups.values() if len(group) > 1]
    singleton = np.ones(len(ids), dtype=bool)
    for group in repeated:
        singleton[group] = False

    assignments = np.full((len(SEEDS), len(ids)), -1, dtype=np.int8)
    audit = []
    for seed_index, seed in enumerate(SEEDS):
        part = assignments[seed_index]
        for site_id in range(len(SITES)):
            indices = np.flatnonzero(sites == site_id)
            rng = np.random.RandomState(seed + 1009 * site_id)
            for code, members in enumerate(hospital_split(indices, labels, rng)):
                part[members] = code

        # Exchange same-site, same-class records to preserve stratified counts.
        for group in repeated:
            destination = part[group[0]]
            for index in group[1:]:
                source = part[index]
                if source == destination:
                    continue
                candidates = np.flatnonzero(singleton & (sites == sites[index]) &
                                            (labels == labels[index]) & (part == destination))
                require(candidates.size, "Cannot keep repeated predictors together")
                replacement = candidates[(seed + index) % candidates.size]
                part[index], part[replacement] = destination, source

        require(np.all(part >= 0), f"Seed {seed}: unassigned records")
        partition_ids = [set(ids[part == code]) for code in range(3)]
        require(len(set.union(*partition_ids)) == len(ids), "Record overlap or duplicate ID")
        for group in repeated:
            require(len(set(part[group])) == 1, "Repeated predictors cross partitions")
        for site_id in range(len(SITES)):
            in_site = sites == site_id
            require(np.array_equal(np.bincount(part[in_site], minlength=3), split_sizes(in_site.sum())),
                    f"Seed {seed}, client {site_id}: unexpected partition size")
            for code, name in enumerate(PARTS):
                y = labels[in_site & (part == code)]
                positives = int(y.sum())
                require((0 < positives < len(y)) == (site_id != 2 or code == 0),
                        f"Seed {seed}, client {site_id}, {name}: unexpected class coverage")
                audit.append(dict(seed=seed, client=site_id, partition=name, n=len(y),
                                  positive=positives, negative=len(y) - positives))
    require(len({part.tobytes() for part in assignments}) == len(SEEDS), "Repeated split seed")
    return assignments, audit, len(repeated)


def standardize(features, assignments):
    transformed, means, scales = [], [], []
    for part in assignments:
        training = features[part == 0][:, CONT_INDEX]
        mean = training.mean(axis=0)
        std = training.std(axis=0, ddof=0)
        scale = np.where(std > 0, std, 1.0)
        values = features.copy()
        values[:, CONT_INDEX] = (values[:, CONT_INDEX] - mean) / scale
        require(np.isfinite(values).all(), "Non-finite standardized features")
        np.testing.assert_allclose(values[part == 0][:, CONT_INDEX].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(values[part == 0][:, CONT_INDEX].std(axis=0), std > 0, atol=1e-12)
        unchanged = [i for i in range(len(FEATURES)) if i not in CONT_INDEX]
        np.testing.assert_array_equal(values[:, unchanged], features[:, unchanged])
        transformed.append(values)
        means.append(mean)
        scales.append(scale)
    return np.stack(transformed), np.stack(means), np.stack(scales)


def summarize(features, sites):
    stats, distributions = [], []
    for name, (label, unit) in CONTINUOUS.items():
        column = features[:, FEATURES.index(name)]
        edges = np.histogram_bin_edges(column, bins=12)
        counts = []
        for site_id in range(len(SITES)):
            values = column[sites == site_id]
            stats.append(dict(client=site_id, feature=name, label=label, unit=unit,
                              mean=float(values.mean()), sd=float(values.std(ddof=1)),
                              min=float(values.min()), max=float(values.max())))
            counts.append(np.histogram(values, bins=edges)[0].tolist())
        distributions.append(dict(name=name, label=label, unit=unit, edges=edges.tolist(), counts=counts))
    return stats, distributions


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    records, hospitals, missing = read_cohort()
    ids = np.array([r[0] for r in records])
    sites = np.array([r[1] for r in records], dtype=np.int8)
    y = np.array([r[2] for r in records], dtype=np.int8)
    X_raw = np.array([r[3:] for r in records], dtype=np.float64)
    require(X_raw.shape == (740, 13) and np.isfinite(X_raw).all(), "Invalid raw feature matrix")
    part, audit, duplicate_groups = fixed_splits(X_raw, y, sites, ids)
    X, mean, scale = standardize(X_raw, part)
    stats, hist = summarize(X_raw, sites)

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "cohort.csv", ("record_id", "client", "y", *FEATURES), records)
    write_csv(OUT / "hospitals.csv", (
        "client", "hospital", "raw", "retained", "excluded", "positive", "negative",
        "positive_rate", "sample_share", "flamby_train", "flamby_test", "zero_chol",
    ), (
        (h["id"], h["name"], h["raw"], h["n"], h["excluded"], h["positive"], h["negative"],
         h["positive"] / h["n"], h["n"] / len(y), *h["default"], h["zero_chol"])
        for h in hospitals
    ))
    write_csv(OUT / "missingness.csv", ("client", "hospital", "source_field", "missing", "retained_field"), missing)
    write_csv(OUT / "feature_stats.csv", stats[0].keys(), (row.values() for row in stats))
    write_csv(OUT / "split_counts.csv", audit[0].keys(), (row.values() for row in audit))
    write_csv(OUT / "splits.csv", ("record_id", "client", "y", *(f"seed_{s}" for s in SEEDS)),
              ((record_id, client, label, *(PARTS[code] for code in part[:, index]))
               for index, (record_id, client, label) in enumerate(zip(ids, sites, y))))
    np.savez_compressed(OUT / "prepared.npz", X=X, X_raw=X_raw, y=y, record_id=ids, client=sites,
                        seeds=SEEDS, partition=part, partition_names=PARTS, feature_names=FEATURES,
                        scaled_feature_names=tuple(CONTINUOUS), scaler_mean=mean, scaler_scale=scale)

    payload = dict(hospitals=hospitals, stats=stats, hist=hist, splits=audit, seeds=SEEDS,
                   duplicateGroups=duplicate_groups, features=FEATURES,
                   updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="minutes"))
    current = REPORT.read_text(encoding="utf-8-sig")
    rendered, changed = re.subn(
        r'(<script id="step1-data" type="application/json">).*?(</script>)',
        lambda m: m[1] + json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c") + m[2],
        current, count=1, flags=re.S,
    )
    require(changed == 1, "Report is missing the step1-data block")
    # Write beside the existing report so replacement can be atomic.
    temp = REPORT.with_suffix(".html.tmp")
    temp.write_text(rendered, encoding="utf-8")
    temp.replace(REPORT)
    print(f"Validated {X.shape}; {len(audit)} hospital/seed/partition checks; {duplicate_groups} repeated-predictor group.")


if __name__ == "__main__":
    main()
