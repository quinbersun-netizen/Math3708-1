"""Reproduce the Step 5 mechanism study and fixed-budget sensitivity analysis."""
import csv
import json
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from bootstrap_eval import TestFold, draw_weights, evaluate_scope
from classification import FIXED_RESULTS, THRESHOLD, classify
from skew_design import CONDITIONS, prepare_seed, scenarios
from step1 import SEEDS
from step2 import CONFIG, natural_clients
from step4 import BOOTSTRAPS, BOOTSTRAP_SEED, SCOPES, summary
from training import batch_lengths, fit, predict_probability

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/step1/prepared.npz"
OUT = FIXED_RESULTS / "step5"
REPORT = ROOT / "progress.html"
CLIENT_PAIRS = tuple(combinations(range(4), 2))
SETTINGS = tuple((e, weight) for e in (1, 2, 5, 10) for weight in ("sample", "uniform"))
REFERENCE = SETTINGS.index((2, "sample"))
METRICS = ("bacc", "auroc", "brier")


def publish(state, message, **fields):
    content = dict(state=state, message=message,
                   updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="minutes"), **fields)
    html = REPORT.read_text(encoding="utf-8-sig")
    block = json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html, matches = re.subn(r'(<script id="step5-data" type="application/json">).*?(</script>)',
                            lambda m: m[1] + block + m[2], html, count=1, flags=re.S)
    if matches != 1:
        raise ValueError("Step 5 progress block missing")
    temp = REPORT.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(REPORT)


def read_csv(path):
    with (FIXED_RESULTS / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    path = OUT / (name + ".csv")
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def controlled_replay(data, scenario, references):
    seed, key = data.seed, scenario.key
    prior_fed, prior_central = (references[seed, key, method] for method in ("fedavg", "central"))
    config = replace(CONFIG, seed=seed, learning_rate=float(prior_fed["learning_rate"]))
    fed = fit(scenario.clients, "fedavg", config, keep_trajectory=True, keep_local_parameters=True)
    central_config = replace(config, learning_rate=float(prior_central["learning_rate"]))
    central = fit(scenario.clients, "central", central_config)
    common = central if config == central_config else fit(scenario.clients, "central", config)
    for result, row in ((fed, prior_fed), (central, prior_central)):
        np.testing.assert_allclose(result.rounds[-1]["val_loss"], float(row["val_loss"]), rtol=0, atol=1e-12)
    sizes = np.array([len(c.y_train) for c in scenario.clients])
    weights = sizes / sizes.sum()
    pair_rows = []
    for index, local in enumerate(fed.local_parameters):
        previous = fed.trajectory[index][0]
        np.testing.assert_allclose(weights @ local, fed.trajectory[index + 1][0], rtol=0, atol=1e-14)
        updates = local - previous
        for a, b in CLIENT_PAIRS:
            u, v = updates[a], updates[b]
            norms = np.linalg.norm(u) * np.linalg.norm(v)
            if norms == 0:
                raise ValueError("Observed zero local update in controlled case")
            pair_rows.append(dict(seed=seed, condition=key, round=index + 1, client_a=a, client_b=b,
                                  update_cosine=float(np.clip(u @ v / norms, -1, 1)),
                                  gradient_cosine=fed.rounds[index + 1]["cosines"][f"{a}-{b}"],
                                  coefficient_distance=float(np.linalg.norm(u[:-1] - v[:-1])),
                                  update_norm_a=float(np.linalg.norm(u)), update_norm_b=float(np.linalg.norm(v))))
    endpoint = fed.local_parameters[-1]
    theta = fed.parameters[0]
    central_common = common.parameters[0]
    central_selected = central.parameters[0]
    coeff_rows = []
    for i, name in enumerate((*data.feature_names, "intercept")):
        coeff_rows.append(dict(seed=seed, condition=key, parameter=name, fedavg=float(theta[i]),
                               central_common_eta=float(central_common[i]), central_selected_eta=float(central_selected[i]),
                               fed_minus_central=float(theta[i] - central_common[i]),
                               local_0=float(endpoint[0, i]), local_1=float(endpoint[1, i]),
                               local_2=float(endpoint[2, i]), local_3=float(endpoint[3, i])))
    value = np.array([r["update_cosine"] for r in pair_rows])
    metric = dict(seed=seed, condition=key, mean_update_cosine=float(value.mean()),
                  negative_update_fraction=float((value < 0).mean()),
                  mean_pair_coefficient_distance=float(np.mean([r["coefficient_distance"] for r in pair_rows])),
                  final_coefficient_gap=float(np.linalg.norm(theta[:-1] - central_common[:-1])),
                  final_tuned_coefficient_gap=float(np.linalg.norm(theta[:-1] - central_selected[:-1])),
                  federated_rate=config.learning_rate, centralized_selected_rate=central_config.learning_rate)
    stress = extreme_label_epochs(data, scenario, config, fed, common) if key == "label_extreme" else []
    return pair_rows, coeff_rows, metric, stress


def extreme_label_epochs(data, scenario, config, fed, central):
    """Compare communication frequency at fixed total work and common learning rate."""
    longer_local = replace(config, local_epochs=10, rounds=6)
    runs = [(config, fed, central), (longer_local, fit(scenario.clients, "fedavg", longer_local),
                                    fit(scenario.clients, "central", longer_local))]
    rows = []
    budget = fed.rounds[-1]
    for settings, federated, pooled in runs:
        for model in (federated, pooled):
            end = model.rounds[-1]
            if (end["steps"], end["samples"]) != (budget["steps"], budget["samples"]):
                raise ValueError("Extreme-label budget mismatch")
        fed_loss = federated.rounds[-1]["val_loss"]
        central_loss = pooled.rounds[-1]["val_loss"]
        delta_w = federated.parameters[0, :-1] - pooled.parameters[0, :-1]
        rows.append(dict(seed=data.seed, local_epochs=settings.local_epochs, rounds=settings.rounds,
                         learning_rate=settings.learning_rate, optimizer_steps=budget["steps"], samples=budget["samples"],
                         fedavg_val_bce=fed_loss, central_val_bce=central_loss, validation_gap=fed_loss - central_loss,
                         coefficient_gap=float(np.linalg.norm(delta_w))))
    return rows


def mechanism_design(cache, total):
    reference = {(int(row["seed"]), row["condition"], row["method"]): row
                 for row in read_csv("step3/runs.csv") if row["method"] in ("fedavg", "central")}
    gaps = {(int(row["seed"]), row["condition"]): float(row["delta_gap"])
            for row in read_csv("step3/gaps.csv") if row["metric"] == "bacc"}
    prepared = [prepare_seed(cache, i) for i in range(len(cache["seeds"]))]
    plans = [scenarios(data) for data in prepared]
    pairs, coefficients, measures, report, stress = [], [], [], [], []
    for i, (key, title, _, _) in enumerate(CONDITIONS):
        publish("running", f"正在复核 {title} 的本地参数轨迹、更新余弦与最终回归系数。",
                completed=i * len(prepared), total=total)
        current_pairs, current_coefficients, current_measures = [], [], []
        for data, plan in zip(prepared, plans, strict=True):
            pair_rows, coeff_rows, measure, stress_rows = controlled_replay(data, plan[i], reference)
            stress.extend(stress_rows)
            current_pairs.extend(pair_rows)
            current_coefficients.extend(coeff_rows)
            current_measures.append(measure | {"step3_delta_gap_bacc": gaps[data.seed, key]})
        stats = dict(condition=key)
        for field in ("mean_update_cosine", "negative_update_fraction", "mean_pair_coefficient_distance",
                      "final_coefficient_gap", "final_tuned_coefficient_gap", "step3_delta_gap_bacc"):
            values = [row[field] for row in current_measures]
            stats[field] = float(np.mean(values))
            stats[field + "_sd"] = float(np.std(values, ddof=1))
        matrix = np.eye(4)
        for a, b in CLIENT_PAIRS:
            matrix[a, b] = matrix[b, a] = np.mean([
                row["update_cosine"] for row in current_pairs if (row["client_a"], row["client_b"]) == (a, b)
            ])
        coeff_means = [dict(name=name, delta=float(np.mean([
                           row["fed_minus_central"] for row in current_coefficients if row["parameter"] == name
                       ]))) for name in (*prepared[0].feature_names, "intercept")]
        report.append(dict(key=key, label=title, matrix=matrix.tolist(), coefficients=coeff_means, **stats))
        pairs.extend(current_pairs)
        coefficients.extend(current_coefficients)
        measures.append(stats)
        print(f"Controlled replay {key}: {len(current_pairs)} paired updates.", flush=True)
    write_csv("drift_pairs", pairs)
    write_csv("coefficients", coefficients)
    write_csv("mechanism_summary", measures)
    write_csv("extreme_label_epochs", stress)
    r = drift_correlation(measures)
    stress_summary = [
        dict(local_epochs=e, rounds=60 // e, **{
            name: summary([row[name] for row in stress if row["local_epochs"] == e])
            for name in ("validation_gap", "coefficient_gap")
        })
        for e in (2, 10)
    ]
    return report, r, stress_summary


def drift_correlation(measures):
    return float(np.corrcoef([row["negative_update_fraction"] for row in measures],
                             [row["step3_delta_gap_bacc"] for row in measures])[0, 1])


def ablation_fit(cache, index, rates, step4_predictions):
    seed = int(cache["seeds"][index])
    train = natural_clients(cache, index)
    sizes = np.array([len(client.y_train) for client in train])
    epoch_steps = sum(len(batch_lengths(int(size), CONFIG.batch_size)) for size in sizes)
    total_epochs = CONFIG.rounds * CONFIG.local_epochs
    test = cache["partition"][index] == 2
    x, y, site, ids = (cache["X"][index, test], cache["y"][test],
                       cache["client"][test], cache["record_id"][test])
    probabilities, records, diagnostics = [], [], []
    for local_epochs, aggregation in SETTINGS:
        config = replace(CONFIG, rounds=total_epochs // local_epochs, local_epochs=local_epochs,
                         learning_rate=rates[seed], seed=seed)
        if config.rounds * local_epochs != total_epochs:
            raise ValueError("Ablation does not preserve the total local epoch budget")
        fit_result = fit(train, "fedavg", config, aggregation=aggregation)
        end = fit_result.rounds[-1]
        if (end["steps"], end["samples"]) != (epoch_steps * total_epochs, sizes.sum() * total_epochs):
            raise ValueError("Ablation training budget mismatch")
        probability = predict_probability(x, fit_result.parameters[0])
        prediction = classify(probability)
        probabilities.append(probability)
        if (local_epochs, aggregation) == (2, "sample"):
            prior = [step4_predictions[seed, str(record_id)] for record_id in ids]
            np.testing.assert_allclose(probability, [float(row["probability"]) for row in prior], rtol=0, atol=1e-14)
            np.testing.assert_array_equal(prediction, [int(row["prediction"]) for row in prior])
            np.testing.assert_array_equal(THRESHOLD, [float(row["threshold"]) for row in prior])
        weights = sizes / sizes.sum() if aggregation == "sample" else np.full(len(train), 1 / len(train))
        diagnostics.append(dict(seed=seed, local_epochs=local_epochs, aggregation=aggregation, rounds=config.rounds,
                                learning_rate=config.learning_rate, threshold=THRESHOLD, val_loss=end["val_loss"],
                                optimizer_steps=end["steps"], samples=end["samples"],
                                equivalent_epochs=end["equivalent_epochs"],
                                **{f"weight_{i}": float(weight) for i, weight in enumerate(weights)}))
        records.extend(dict(seed=seed, local_epochs=local_epochs, aggregation=aggregation, record_id=str(record_id),
                            client=int(client), y=int(label), probability=float(prob), threshold=THRESHOLD, prediction=int(pred))
                       for record_id, client, label, prob, pred in zip(ids, site, y, probability, prediction, strict=True))
    return TestFold(seed, ids, site, y, np.stack(probabilities)), diagnostics, records


def assess_ablation(folds, weights, diagnostics, site, label):
    points, bootstrap, counts = evaluate_scope(folds, weights, site)
    by_metric = {metric: np.stack([row[metric] for row in points]) for metric in METRICS}
    draws = {metric: np.mean([row[metric] for row in bootstrap], axis=0) for metric in METRICS}
    seed_rows, summaries, contrasts = [], [], []
    for f, ((positive, negative), entries) in enumerate(zip(counts, diagnostics, strict=True)):
        for s, entry in enumerate(entries):
            numbers = {metric: float(value[f, s]) if np.isfinite(value[f, s]) else None
                       for metric, value in by_metric.items()}
            seed_rows.append(entry | dict(hospital=label, positive=positive, negative=negative, **numbers))

    def fields_from(result, prefix):
        return {prefix + "_" + key: val for key, val in result.items()}

    for s, (epochs, strategy) in enumerate(SETTINGS):
        row = dict(hospital=label, local_epochs=epochs, aggregation=strategy,
                   rounds=diagnostics[0][s]["rounds"])
        for metric, values in by_metric.items():
            absolute = summary(values[:, s], draws[metric][:, s])
            difference = summary(values[:, s] - values[:, REFERENCE], draws[metric][:, s] - draws[metric][:, REFERENCE])
            row.update(fields_from(absolute, metric))
            row.update(fields_from(difference, metric + "_difference"))
        summaries.append(row)

    for sample in range(0, len(SETTINGS), 2):
        equal = sample + 1
        row = dict(hospital=label, local_epochs=SETTINGS[sample][0])
        for metric, values in by_metric.items():
            difference = summary(values[:, equal] - values[:, sample], draws[metric][:, equal] - draws[metric][:, sample])
            row.update(fields_from(difference, metric))
        contrasts.append(row)
    return seed_rows, summaries, contrasts


def ablation_design(cache, controlled, total):
    rates = {int(row["seed"]): float(row["learning_rate"])
             for row in read_csv("step4/training.csv") if row["method"] == "fedavg"}
    reference = {(int(row["seed"]), row["record_id"]): row
                 for row in read_csv("step4/predictions.csv") if row["method"] == "fedavg"}
    folds, diagnostics, prediction_rows = [], [], []
    for i, seed in enumerate(cache["seeds"]):
        publish("running", f"机制回放完成。正在运行真实医院种子 {seed} 的 8 种本地 epoch 与聚合配置。",
                completed=controlled + i * len(SETTINGS), total=total)
        fold, entries, records = ablation_fit(cache, i, rates, reference)
        folds.append(fold)
        diagnostics.append(entries)
        prediction_rows.extend(records)
        print(f"Natural-site sensitivity seed {seed}: {len(entries)} configurations.", flush=True)

    return save_ablation(folds, diagnostics, prediction_rows, total)


def save_ablation(folds, diagnostics, prediction_rows, total):
    publish("running", "正在用共享的记录权重计算各配置和权重差异的配对 95% 区间。",
            completed=total, total=total)
    weights, discarded = draw_weights(folds, BOOTSTRAPS, BOOTSTRAP_SEED)
    per_seed, group_rows, contrast_rows, report = [], [], [], []
    for site, label in SCOPES:
        seeds, group, contrast = assess_ablation(folds, weights, diagnostics, site, label)
        per_seed.extend(seeds)
        group_rows.extend(group)
        contrast_rows.extend(contrast)
        report.append(dict(site=site, label=label, results=group, contrasts=contrast))
    write_csv("ablation", per_seed)
    write_csv("ablation_summary", group_rows)
    write_csv("weight_contrasts", contrast_rows)
    write_csv("predictions", prediction_rows)
    return report, discarded


def main():
    controlled = len(CONDITIONS) * len(SEEDS)
    natural = len(SETTINGS) * len(SEEDS)
    total = controlled + natural
    publish("running", "正在载入扩展后的受控偏斜、真实医院固定划分及已有验证选参。", completed=0, total=total)
    try:
        with np.load(CACHE, allow_pickle=False) as handle:
            cache = {key: handle[key] for key in ("X", "X_raw", "y", "client", "partition", "record_id",
                                                  "seeds", "feature_names", "scaled_feature_names")}
        OUT.mkdir(parents=True, exist_ok=True)
        mechanisms, correlation, stress = mechanism_design(cache, total)
        ablation, discarded = ablation_design(cache, controlled, total)
        publish("complete", "客户端更新热力图、回归系数对比、固定预算消融和配对区间均已生成。",
                completed=total, total=total, controlled_runs=controlled,
                natural_runs=natural, bootstraps=BOOTSTRAPS, discarded=discarded, mechanisms=mechanisms,
                correlation=correlation, ablation=ablation, stress=stress)
        print(f"Step 5 complete: {controlled} controlled replays and {natural} natural-hospital fits; "
              f"{discarded} draws discarded.")
    except Exception:
        publish("failed", "Step 5 核验中断。请查看运行日志。")
        raise


if __name__ == "__main__":
    main()

