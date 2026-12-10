"""Reuse the archived models and predictions to reproduce the fixed-0.5 results."""
import csv
import json
import re
from dataclasses import replace
from shutil import copyfile

import numpy as np

import step2
import step3
import step4
import step5
from bootstrap_eval import TestFold
from classification import FIXED_RESULTS, THRESHOLD, classify
from skew_design import CONDITIONS, prepare_seed, scenarios

ROOT = step3.ROOT
ARCHIVE = ROOT / "data"
HISTORICAL_REPORT = ROOT / "progress-validation-threshold.html"
TOLERANCE = 1e-12


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def saved_report(step):
    html = HISTORICAL_REPORT.read_text(encoding="utf-8-sig")
    data = json.loads(re.search(rf'<script id="step{step}-data" type="application/json">(.*?)</script>', html, re.S)[1])
    return {key: value for key, value in data.items() if key not in ("state", "message", "updated")}


def reuse_phase_one(cache):
    old = {(int(row["seed"]), row["condition"], row["method"]): row
           for row in read_csv(ARCHIVE / "step3/runs.csv")}
    coefficients = {(int(row["seed"]), row["condition"], row["parameter"]): row
                    for row in read_csv(ARCHIVE / "step5/coefficients.csv")}
    fields = {"fedavg": "fedavg", "central": "central_selected_eta"}
    seeds = cache["seeds"].tolist()
    prepared = [prepare_seed(cache, i) for i in range(len(seeds))]
    runs, predictions = [], []
    for plan in zip(*(scenarios(data) for data in prepared), strict=True):
        for data, scenario in zip(prepared, plan, strict=True):
            fingerprints = dict(train=step3.fingerprint(data.record_ids[np.concatenate(scenario.indices)]),
                                val=step3.fingerprint(data.record_ids[data.validation]),
                                test=step3.fingerprint(data.record_ids[data.test]))
            for method in step3.METHODS:
                prior = old[data.seed, scenario.key, method]
                for key, digest in fingerprints.items():
                    if digest != prior[f"{key}_ids_sha256"]:
                        raise ValueError(f"Split changed for {data.seed}/{scenario.key}/{method}: {key}")
                if method == "limit":
                    config = replace(step2.CONFIG, seed=data.seed)
                    model = step3.long_reference(scenario.clients, config, float(prior["learning_rate"]))
                    last = model.rounds[-1]
                    observed = (model.checkpoint_round, model.stop_reason, last["round"], last["steps"], last["samples"])
                    expected = (int(prior["checkpoint_round"]), prior["stop"], int(prior["rounds"]),
                                int(prior["optimizer_steps"]), int(prior["train_visits"]))
                    if observed != expected:
                        raise ValueError(f"Long reference checkpoint or budget changed for {data.seed}/{scenario.key}")
                    np.testing.assert_allclose(model.rounds[model.checkpoint_round]["val_loss"],
                                               float(prior["val_loss"]), rtol=0, atol=TOLERANCE)
                    theta = model.parameters[0]
                else:
                    theta = np.array([float(coefficients[data.seed, scenario.key, name][fields[method]])
                                      for name in (*data.feature_names, "intercept")])
                metrics, records = step3.evaluate_model(data, scenario, method, theta)
                for metric, source in (("bce", "bce"), ("brier", "brier"), ("auroc", "auroc"), ("bacc", "bacc05")):
                    np.testing.assert_allclose(metrics[metric], float(prior[source]), rtol=0, atol=TOLERANCE,
                                               err_msg=f"{data.seed}/{scenario.key}/{method}: {metric}")
                conflict = prior["negative_cosine_fraction"]
                runs.append({key: value for key, value in prior.items() if key != "bacc05"} | metrics
                            | {"seed": data.seed, "negative_cosine_fraction": float(conflict) if conflict else None})
                predictions.extend(records)
        print(f"Phase one {plan[0].key}: verified stored metrics across five splits.", flush=True)

    step3.OUT.mkdir(parents=True, exist_ok=True)
    for name in ("rounds", "trials", "calibration", "early_convergence", "client_audit", "assignments"):
        copyfile(ARCHIVE / "step3" / (name + ".csv"), step3.OUT / (name + ".csv"))
    gaps, summaries, groups = step3.aggregate(runs, seeds)
    comparisons, h1 = step3.compare_h1(runs, gaps, seeds)
    paired, paired_summary = step3.paired_bacc(runs, seeds)
    for name, rows in (("runs", runs), ("gaps", gaps), ("summary", summaries), ("h1", comparisons),
                       ("predictions", predictions), ("paired_bacc", paired), ("paired_bacc_summary", paired_summary)):
        step3.write_csv(name + ".csv", rows)
    report = saved_report(3) | {"groups": groups, "h1": h1}
    step3.publish("complete", "150 组主实验均按固定阈值 0.5 评估。各次 BCE、Brier、AUROC 与原结果核对通过。", **report)
    return gaps


def saved_predictions(cache, records, model_keys, models):
    rows = {(int(row["seed"]), tuple(row[key] for key in model_keys), row["record_id"]): row for row in records}
    folds = []
    used = 0
    for i, value in enumerate(cache["seeds"]):
        seed = int(value)
        test = cache["partition"][i] == 2
        ids, sites, y = (cache[key][test] for key in ("record_id", "client", "y"))
        probability = []
        for model in models:
            matched = [rows[seed, model, record] for record in ids]
            np.testing.assert_array_equal([int(row["client"]) for row in matched], sites)
            np.testing.assert_array_equal([int(row["y"]) for row in matched], y)
            probability.append([float(row["probability"]) for row in matched])
            used += len(matched)
        folds.append(TestFold(seed, ids, sites, y, np.array(probability)))
    if used != len(records) or used != len(rows):
        raise ValueError("Archived predictions do not match the full held-out record and method grid")
    predicted = classify([float(row["probability"]) for row in records])
    fixed = [row | {"threshold": THRESHOLD, "prediction": int(label)} for row, label in zip(records, predicted, strict=True)]
    return folds, fixed


def reuse_phase_two(cache):
    archived = ARCHIVE / "step4"
    folds, records = saved_predictions(cache, read_csv(archived / "predictions.csv"), ("method",),
                                        [(method,) for method in step4.METHODS])
    old = {(int(row["seed"]), row["hospital"], row["method"]): row for row in read_csv(archived / "metrics.csv")}
    losses = [{(site, method): float(old[fold.seed, name, method]["val_loss"])
               for site, name in step4.SCOPES for method in step4.METHODS} for fold in folds]
    step4.save_evaluation(folds, losses, read_csv(archived / "training.csv"), records)
    return {(row["seed"], row["record_id"]): row for row in records if row["method"] == "fedavg"}


def reuse_sensitivity(cache, gaps, main_predictions):
    archived = ARCHIVE / "step5"
    models = [(str(epochs), weight) for epochs, weight in step5.SETTINGS]
    folds, records = saved_predictions(cache, read_csv(archived / "predictions.csv"), ("local_epochs", "aggregation"), models)
    for row in records:
        if (row["local_epochs"], row["aggregation"]) == ("2", "sample"):
            prior = main_predictions[row["seed"], row["record_id"]]
            np.testing.assert_allclose(float(row["probability"]), float(prior["probability"]), rtol=0, atol=1e-14)
            if row["prediction"] != prior["prediction"]:
                raise ValueError("Step 4 and Step 5 disagree on the reference classification")
    ablations = {(int(row["seed"]), row["local_epochs"], row["aggregation"]): row
                 for row in read_csv(archived / "ablation.csv") if row["hospital"] == "合并测试集"}
    diagnostics = [[{key: value for key, value in ablations[(fold.seed, *model)].items()
                     if key not in ("hospital", "positive", "negative", *step5.METRICS)} | {"seed": fold.seed, "threshold": THRESHOLD}
                    for model in models] for fold in folds]
    for entries in diagnostics:
        for entry in entries:
            for key in ("rounds", "local_epochs", "optimizer_steps", "samples"):
                entry[key] = int(entry[key])

    step5.OUT.mkdir(parents=True, exist_ok=True)
    for name in ("drift_pairs", "coefficients", "extreme_label_epochs"):
        copyfile(archived / (name + ".csv"), step5.OUT / (name + ".csv"))
    by_condition = {condition: step3.stats([row["delta_gap"] for row in gaps
                    if row["condition"] == condition and row["metric"] == "bacc"]) for condition, *_ in CONDITIONS}

    def updated(row):
        stats = by_condition[row["condition"]]
        return row | {"step3_delta_gap_bacc": stats["mean"], "step3_delta_gap_bacc_sd": stats["sd"]}

    measures = [updated(row) for row in read_csv(archived / "mechanism_summary.csv")]
    step5.write_csv("mechanism_summary", measures)
    report = saved_report(5)
    ablation, discarded = step5.save_ablation(folds, diagnostics, records, report["total"])
    report.update(mechanisms=[updated(row) for row in report["mechanisms"]], ablation=ablation, discarded=discarded,
                  correlation=step5.drift_correlation([updated(row) for row in report["mechanisms"]]))
    step5.publish("complete", "固定 0.5 下的消融、权重对比和配对区间已重算，更新冲突与 BAcc 差距的关联已更新。", **report)


def verify_and_compare():
    """Verify invariant columns and record every threshold-dependent value side by side."""
    comparisons, audit = [], {}
    for step in (2, 3, 4, 5):
        for source in sorted((ARCHIVE / f"step{step}").glob("*.csv")):
            target = FIXED_RESULTS / f"step{step}" / source.name
            label = f"step{step}/{source.name}"
            old, new = read_csv(source), read_csv(target)
            if label in ("step3/gaps.csv", "step3/summary.csv"):
                old = [row for row in old if row["metric"] != "bacc05"]
            if len(old) != len(new):
                raise ValueError(f"Row count changed in {label}")
            largest = 0.0
            for index, (before, after) in enumerate(zip(old, new, strict=True), 1):
                if set(before) - {"bacc05"} != set(after):
                    raise ValueError(f"Unexpected columns in {label}")
                if "metric" in after and before["metric"] != after["metric"]:
                    raise ValueError(f"Metric rows are out of order in {label}:{index}")
                for key in ("threshold", "cutoff"):
                    if key in after and float(after[key]) != THRESHOLD:
                        raise ValueError(f"Unexpected classification threshold in {label}:{index}")
                if "prediction" in after and int(after["prediction"]) != classify(float(after["probability"])):
                    raise ValueError(f"Incorrect classification in {label}:{index}")
                for key, value in after.items():
                    depends_on_threshold = (
                        "bacc" in key or key in ("prediction", "threshold", "cutoff", "balanced_accuracy", "judgement", "excludes_zero")
                        or (key in ("mean", "sd", "ci_low", "ci_high", "gap", "balanced_gap", "delta_gap", "central_change", "fedavg_change")
                            and (after.get("metric") == "bacc" or source.stem in ("gain_summary", "h2")))
                        or (source.stem == "bootstrap_gains" and key != "replicate")
                    )
                    previous = before[key]
                    try:
                        difference = float(value) - float(previous)
                    except ValueError:
                        difference = None
                    if depends_on_threshold:
                        comparisons.append(dict(file=label, row=index, column=key, previous=previous, fixed_05=value,
                                                fixed_minus_previous=difference))
                    elif previous != value:
                        if difference is None or not np.isfinite(difference) or abs(difference) > TOLERANCE:
                            raise ValueError(f"Invariant changed at {label}:{index}, {key}: {previous} → {value}")
                        largest = max(largest, abs(difference))
            audit[label] = {"rows_checked": len(new), "max_invariant_absolute_difference": largest}
    with (FIXED_RESULTS / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    (FIXED_RESULTS / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main():
    # Step 2 has no saved validation predictions or checkpoints for this audit.
    step2.main()
    with np.load(step3.CACHE, allow_pickle=False) as file:
        cache = {name: file[name] for name in ("X_raw", "y", "client", "partition", "record_id", "seeds",
                                              "feature_names", "scaled_feature_names")}
    gaps = reuse_phase_one(cache)
    main_predictions = reuse_phase_two(cache)
    reuse_sensitivity(cache, gaps, main_predictions)
    audit = verify_and_compare()
    print(f"Verified threshold-independent fields across {len(audit)} archived result files.")


if __name__ == "__main__":
    main()
