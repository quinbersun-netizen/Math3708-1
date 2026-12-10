"""Run the paired Step 3 single-skew experiment and update progress.html."""
import csv
import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from classification import FIXED_RESULTS, THRESHOLD, balanced_accuracy, classify
from skew_design import CONDITIONS, LEVELS, prepare_seed, scenarios
from step1 import SEEDS
from step2 import CONFIG, RATES, tune
from training import batch_lengths, fit, logits, sigmoid

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/step1/prepared.npz"
OUT = FIXED_RESULTS / "step3"
REPORT = ROOT / "progress.html"
METHODS = ("fedavg", "central", "limit")
H1_METRICS = ("bacc", "auroc")
LOSS_METRICS = ("brier", "bce")
METRICS = (*H1_METRICS, *LOSS_METRICS)
EARLY_ROUNDS = (5, 10, 30)
CALIBRATION_BINS = 10


def write_csv(name, rows):
    rows = iter(rows)
    first = next(rows)
    path = OUT / name
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    temp.replace(path)


def publish(state, message, **fields):
    content = dict(state=state, message=message,
                   updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="minutes"), **fields)
    html = REPORT.read_text(encoding="utf-8-sig")
    payload = json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html, matches = re.subn(r'(<script id="step3-data" type="application/json">).*?(</script>)',
                            lambda match: match[1] + payload + match[2], html, count=1, flags=re.S)
    if matches != 1:
        raise ValueError("Step 3 progress section is missing")
    temp = REPORT.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(REPORT)


def fingerprint(record_ids):
    return hashlib.sha256("\n".join(sorted(record_ids)).encode("utf-8")).hexdigest()


def long_reference(clients, config, rate):
    longer = replace(config, rounds=240, learning_rate=rate, patience=20, min_delta=1e-5)
    return fit(clients, "central", longer)


def evaluate_model(data, scenario, method, parameters):
    validation_logits = [logits(c.x_val, parameters) for c in scenario.clients]
    labels = np.concatenate([c.y_val for c in scenario.clients])
    if len(labels) != len(data.validation):
        raise ValueError("Validation records were duplicated or dropped")
    y = data.y[data.test]
    z = logits(data.x[data.test], parameters)
    probability = sigmoid(z)
    metrics = dict(threshold=THRESHOLD, val_bacc=balanced_accuracy(labels, sigmoid(np.concatenate(validation_logits))),
                   bacc=balanced_accuracy(y, probability), auroc=float(roc_auc_score(y, probability)),
                   brier=float(np.mean((probability - y) ** 2)), bce=float(np.mean(np.logaddexp(0, z) - y * z)))
    predictions = [dict(seed=data.seed, condition=scenario.key, method=method, record_id=str(record),
                        y=int(label), probability=float(p), threshold=THRESHOLD, prediction=int(pred))
                   for record, label, p, pred in zip(data.record_ids[data.test], y, probability, classify(probability), strict=True)]
    return metrics, predictions


def run_case(data, scenario):
    clients = scenario.clients
    config = replace(CONFIG, seed=data.seed)
    total_train = sum(len(c.y_train) for c in clients)
    steps_per_epoch = sum(len(batch_lengths(len(c.y_train), config.batch_size)) for c in clients)
    y_test = data.y[data.test]
    if len(np.unique(y_test)) != 2:
        raise ValueError("Step 3 global test set needs both classes")
    rows, logs, trials, calibration, predictions = [], [], [], [], []
    curves = {}
    rates = {}
    for method in METHODS:
        if method == "limit":
            rate = rates["central"]
            result = long_reference(clients, config, rate)
        else:
            (rate, result), candidates = tune(clients, method, config)
            for candidate, output in candidates:
                trials.append(dict(seed=data.seed, condition=scenario.key, method=method,
                                   learning_rate=candidate, selected=candidate == rate,
                                   validation_loss=output.rounds[-1]["val_loss"]))
        rates[method] = rate

        metrics, records = evaluate_model(data, scenario, method, result.parameters[0])
        predictions.extend(records)
        probability = np.array([row["probability"] for row in records])
        bin_ids = np.minimum((probability * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
        for bin_index in range(CALIBRATION_BINS):
            take = bin_ids == bin_index
            calibration.append(dict(seed=data.seed, condition=scenario.key, method=method, bin=bin_index,
                                    low=bin_index / CALIBRATION_BINS, high=(bin_index + 1) / CALIBRATION_BINS,
                                    n=int(take.sum()), probability_sum=float(probability[take].sum()),
                                    positive=int(y_test[take].sum())))
        last = result.rounds[-1]
        all_cosines = [value for row in result.rounds for value in row["cosines"].values() if value is not None]
        negative_fraction = sum(value < 0 for value in all_cosines) / len(all_cosines) if all_cosines else None
        for row in result.rounds:
            expected_epochs = row["round"] * config.local_epochs
            if (row["steps"], row["samples"]) != (steps_per_epoch * expected_epochs, total_train * expected_epochs):
                raise ValueError(f"{scenario.key}/{method}: budget mismatch at round {row['round']}")
            fields = {key: value for key, value in row.items() if key not in ("cosines", "client_diagnostics")}
            cosines = {f"cosine_{a}-{b}": row["cosines"].get(f"{a}-{b}") for a in range(4) for b in range(a + 1, 4)}
            logs.append(dict(seed=data.seed, condition=scenario.key, method=method, **fields, **cosines,
                             checkpoint=row["round"] == result.checkpoint_round))
        rows.append(dict(seed=data.seed, condition=scenario.key, method=method, learning_rate=rate, l2=config.l2,
                         batch_size=config.batch_size, local_epochs=config.local_epochs, rounds=last["round"],
                         checkpoint_round=result.checkpoint_round, stop=result.stop_reason,
                         train_n=total_train, val_n=len(data.validation), test_n=len(y_test),
                         train_ids_sha256=fingerprint(data.record_ids[np.concatenate(scenario.indices)]),
                         val_ids_sha256=fingerprint(data.record_ids[data.validation]),
                         test_ids_sha256=fingerprint(data.record_ids[data.test]),
                         optimizer_steps=last["steps"], train_visits=last["samples"],
                         equivalent_epochs=last["equivalent_epochs"],
                         val_loss=result.rounds[result.checkpoint_round]["val_loss"],
                         **metrics,
                         mean_cosine=float(np.mean(all_cosines)) if all_cosines else None,
                         negative_cosine_fraction=negative_fraction))
        curves[method] = [row["val_loss"] for row in result.rounds]
    return rows, logs, trials, curves, calibration, predictions


def stats(values):
    values = np.asarray(values)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)))


def aggregate(runs, seeds):
    index = {(r["seed"], r["condition"], r["method"]): r for r in runs}
    gaps, summaries, grouped = [], [], []
    for key, label, family, level in CONDITIONS:
        combined = dict(key=key, label=label, family=family, level=level, metrics={})
        for metric in METRICS:
            values = {}
            for method in METHODS:
                summary = stats([index[(seed, key, method)][metric] for seed in seeds])
                values[method] = summary
                summaries.append(dict(condition=key, metric=metric, method=method, n=len(seeds), **summary))
            delta, pooled_delta = [], []
            for seed in seeds:
                central = index[(seed, key, "central")][metric]
                fed = index[(seed, key, "fedavg")][metric]
                central_base = index[(seed, "balanced", "central")][metric]
                fed_base = index[(seed, "balanced", "fedavg")][metric]
                # In every displayed gap, positive means a FedAvg disadvantage.
                direction = -1 if metric in LOSS_METRICS else 1
                gap = direction * (central - fed)
                balanced_gap = direction * (central_base - fed_base)
                increment = gap - balanced_gap
                gaps.append(dict(seed=seed, condition=key, metric=metric, gap=gap,
                                 balanced_gap=balanced_gap, delta_gap=increment,
                                 central_change=central - central_base, fedavg_change=fed - fed_base))
                delta.append(increment)
                pooled_delta.append(central - central_base)
            values["delta_gap"] = stats(delta)
            values["central_change"] = stats(pooled_delta)
            combined["metrics"][metric] = values
        grouped.append(combined)
    return gaps, summaries, grouped


def compare_h1(runs, gaps, seeds):
    lookup = {(r["seed"], r["condition"], r["metric"]): r["delta_gap"] for r in gaps}
    conflict = {(r["seed"], r["condition"]): r["negative_cosine_fraction"] for r in runs if r["method"] == "fedavg"}
    rows, results = [], []
    for level, strength in LEVELS:
        reference = f"quantity_{level}"
        for family, family_name in (("label", "标签"), ("feature", "特征")):
            target = f"{family}_{level}"
            differences = {metric: [lookup[(seed, target, metric)] - lookup[(seed, reference, metric)] for seed in seeds]
                           for metric in H1_METRICS}
            differences["conflict"] = [conflict[(seed, target)] - conflict[(seed, reference)] for seed in seeds]
            comparison = dict(label=f"{strength} · {family_name} − 数量",
                              measures={metric: stats(values) | {"positive": sum(v > 1e-12 for v in values)}
                                        for metric, values in differences.items()})
            for seed, bacc, auroc, gradient in zip(seeds, differences["bacc"], differences["auroc"],
                                                  differences["conflict"], strict=True):
                rows.append(dict(seed=seed, condition=target, reference=reference,
                                 bacc_difference=bacc, auroc_difference=auroc, negative_cosine_difference=gradient))
            results.append(comparison)
    return rows, results


def paired_bacc(runs, seeds):
    bacc = {(r["seed"], r["condition"], r["method"]): r["bacc"] for r in runs}
    rows, summaries = [], []
    for condition, *_ in CONDITIONS:
        comparisons = [(method, "balanced", method) for method in METHODS]
        comparisons.append(("fedavg", condition, "central"))
        for method, ref_condition, ref_method in comparisons:
            key = dict(condition=condition, method=method, reference_condition=ref_condition, reference_method=ref_method)
            values = [100 * (bacc[seed, condition, method] - bacc[seed, ref_condition, ref_method]) for seed in seeds]
            rows.extend(dict(seed=seed, **key, difference_pp=value) for seed, value in zip(seeds, values, strict=True))
            summaries.append(dict(**key, n=len(seeds), **{name + "_pp": v for name, v in stats(values).items()}))
    return rows, summaries


def convergence_summary(details, seeds):
    index = {(row["seed"], row["key"]): row["curves"] for row in details}
    rows, grouped = [], {}
    for key, _, _, _ in CONDITIONS:
        grouped[key] = []
        for round_number in EARLY_ROUNDS:
            current = []
            for seed in seeds:
                curves = index[seed, key]
                fed, central = (curves[m][round_number] for m in ("fedavg", "central"))
                baseline = index[seed, "balanced"]
                gap = fed - central
                record = dict(seed=seed, condition=key, round=round_number, fedavg_val_bce=fed,
                              central_val_bce=central, gap=gap,
                              delta_gap=gap - (baseline["fedavg"][round_number] - baseline["central"][round_number]))
                current.append(record)
            rows.extend(current)
            grouped[key].append(dict(round=round_number, **{
                name: stats([row[name] for row in current])
                for name in ("fedavg_val_bce", "central_val_bce", "gap", "delta_gap")
            }))
    return rows, grouped


def reliability_summary(rows):
    pooled = {}
    for row in rows:
        key = row["condition"], row["method"], row["bin"]
        counts = pooled.setdefault(key, [0, 0.0, 0])
        counts[0] += row["n"]
        counts[1] += row["probability_sum"]
        counts[2] += row["positive"]
    grouped = {key: {method: [] for method in METHODS} for key, *_ in CONDITIONS}
    for (key, method, bin_index), (n, score_sum, positive) in pooled.items():
        if n:
            grouped[key][method].append(dict(bin=bin_index, n=n, mean_probability=score_sum / n,
                                            observed_rate=positive / n))
    return grouped


def main():
    expected_runs = len(CONDITIONS) * len(SEEDS) * len(METHODS)
    publish("running", "正在构建四级偏斜条件并检查训练池、客户端配额与方案 A 偏移。",
            completed=0, total=expected_runs)
    try:
        with np.load(CACHE, allow_pickle=False) as handle:
            cache = {key: handle[key] for key in ("X_raw", "y", "client", "partition", "record_id",
                                                  "seeds", "feature_names", "scaled_feature_names")}
        seeds = cache["seeds"].tolist()
        prepared = [prepare_seed(cache, index) for index in range(len(seeds))]
        plans = [[(data, scenario) for scenario in scenarios(data)] for data in prepared]
        pairs = [pair for group in zip(*plans, strict=True) for pair in group]
        total = len(pairs) * len(METHODS)
        audit = [row for _, scenario in pairs for row in scenario.audit]
        OUT.mkdir(parents=True, exist_ok=True)
        write_csv("client_audit.csv", audit)
        write_csv("assignments.csv", (
            dict(seed=data.seed, condition=scenario.key, client=site, record_id=str(data.record_ids[index]),
                 source_client=int(data.source_site[index]), y=int(data.y[index]))
            for data, scenario in pairs for site, indices in enumerate(scenario.indices) for index in indices
        ))
        print(f"Preflight complete: {len(audit)} client audit rows, before training.", flush=True)

        runs, logs, trials, details, calibration, predictions = [], [], [], [], [], []
        for index, (data, scenario) in enumerate(pairs):
            publish("running", f"训练前审计通过。正在运行 {scenario.key}，种子 {data.seed}。",
                    completed=len(runs), total=total)
            current, trajectory, candidates, curves, bins, records = run_case(data, scenario)
            predictions.extend(records)
            calibration.extend(bins)
            runs.extend(current)
            logs.extend(trajectory)
            trials.extend(candidates)
            details.append(dict(seed=data.seed, key=scenario.key, audit=scenario.audit, curves=curves,
                                runs=[{key: row[key] for key in ("method", "rounds", "checkpoint_round", "stop",
                                                                 "optimizer_steps", "train_visits", "val_loss")}
                                      for row in current]))
            if (index + 1) % len(seeds) == 0:
                print(f"{scenario.key}: {len(runs)}/{total} main runs complete.", flush=True)
        if len(runs) != total or total != expected_runs:
            raise AssertionError("Incomplete Step 3 experiment matrix")
        gaps, summary, groups = aggregate(runs, seeds)
        comparisons, h1 = compare_h1(runs, gaps, seeds)
        paired, paired_summary = paired_bacc(runs, seeds)
        early_rows, early = convergence_summary(details, seeds)
        for name, rows in (("runs", runs), ("rounds", logs), ("trials", trials), ("gaps", gaps),
                           ("summary", summary), ("h1", comparisons), ("calibration", calibration),
                           ("early_convergence", early_rows), ("predictions", predictions),
                           ("paired_bacc", paired), ("paired_bacc_summary", paired_summary)):
            write_csv(f"{name}.csv", rows)
        publish("complete", f"{len(CONDITIONS)} 种条件、{len(seeds)} 个种子与 {len(METHODS)} 种训练方式已核验。方案 A、概率误差与早期收敛结果已更新。",
                completed=len(runs), total=total, seeds=seeds, groups=groups, h1=h1, details=details,
                train_n=runs[0]["train_n"], val_n=runs[0]["val_n"], test_n=runs[0]["test_n"],
                rounds=CONFIG.rounds, rates=RATES, early=early,
                reliability=reliability_summary(calibration))
        print(f"Finished {len(runs)} runs and {len(logs)} round logs.")
    except Exception:
        publish("failed", "Step 3 运行中断。请查看运行日志；已写入的训练前审计可单独核查。")
        raise


if __name__ == "__main__":
    main()

