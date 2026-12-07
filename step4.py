"""Run Step 4 with the original hospital memberships and update progress.html."""
import csv
import json
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from bootstrap_eval import TestFold, draw_weights, evaluate_scope
from step2 import CLIENT_NAMES, CONFIG, assert_matched_budget, natural_clients, tune
from training import logits, sigmoid

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/step1/prepared.npz"
OUT = ROOT / "data/step4"
REPORT = ROOT / "progress.html"
METHODS = ("fedavg", "central", "local")
SCOPES = tuple(enumerate(CLIENT_NAMES)) + ((None, "合并测试集"),)
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 370804
ALPHA = 0.05


def publish(state, message, **fields):
    data = dict(state=state, message=message,
                updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="minutes"), **fields)
    html = REPORT.read_text(encoding="utf-8-sig")
    block = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html, matches = re.subn(r'(<script id="step4-data" type="application/json">).*?(</script>)',
                            lambda m: m[1] + block + m[2], html, count=1, flags=re.S)
    if matches != 1:
        raise ValueError("Step 4 report block missing")
    temp = REPORT.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(REPORT)


def write_csv(name, rows):
    path = OUT / (name + ".csv")
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train_fold(data, index):
    seed = int(data["seeds"][index])
    config = replace(CONFIG, seed=seed)
    clients = natural_clients(data, index)
    results = {method: tune(clients, method, config)[0] for method in METHODS}
    assert_matched_budget(clients, results, config)
    x = data["X"][index]
    part, y, sites = data["partition"][index], data["y"], data["client"]
    test = part == 2
    probabilities = np.empty((len(METHODS), test.sum()))
    predictions = np.empty((len(METHODS), test.sum()), dtype=np.int8)
    thresholds = np.empty_like(probabilities)
    validation_losses, scope_thresholds, training = {}, {}, []
    for m, method in enumerate(METHODS):
        rate, fit = results[method]
        total_validation_loss, total_validation = 0.0, 0
        for i, client in enumerate(clients):
            site = client.client
            mask = sites[test] == site
            theta = fit.parameters[i] if method == "local" else fit.parameters[0]
            cutoff = fit.thresholds[site if method == "local" else "pooled"].cutoff
            probability = sigmoid(logits(x[test][mask], theta))
            probabilities[m, mask] = probability
            predictions[m, mask] = probability >= cutoff
            thresholds[m, mask] = cutoff
            z = logits(client.x_val, theta)
            losses = np.logaddexp(0, z) - client.y_val * z
            total_validation_loss += float(losses.sum())
            total_validation += len(losses)
            validation_losses[site, method] = float(losses.mean())
            scope_thresholds[site, method] = cutoff
        validation_losses[None, method] = total_validation_loss / total_validation
        scope_thresholds[None, method] = None if method == "local" else fit.thresholds["pooled"].cutoff
        finish = fit.rounds[-1]
        training.append(dict(seed=seed, method=method, learning_rate=rate, batch_size=config.batch_size,
                             l2=config.l2, rounds=config.rounds, local_epochs=config.local_epochs,
                             optimizer_steps=finish["steps"], train_visits=finish["samples"],
                             equivalent_epochs=finish["equivalent_epochs"], validation_loss=finish["val_loss"]))
        if abs(finish["val_loss"] - validation_losses[None, method]) > 1e-12:
            raise AssertionError("Pooled validation cross-entropy mismatch")

    fold = TestFold(seed, data["record_id"][test], sites[test], y[test], probabilities, predictions)
    detail = [dict(seed=seed, client=int(site), record_id=record, y=int(label), method=method,
                   probability=float(probabilities[m, i]), threshold=float(thresholds[m, i]),
                   prediction=int(predictions[m, i]))
              for i, (record, site, label) in enumerate(zip(fold.ids, fold.site, fold.y, strict=True))
              for m, method in enumerate(METHODS)]
    return fold, validation_losses, scope_thresholds, training, detail


def summary(values, draws=None, alpha=ALPHA):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return dict(mean=None, sd=None, ci_low=None, ci_high=None)
    lower, upper = (None, None) if draws is None else np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist()
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)), ci_low=lower, ci_high=upper)


def steps(positive, negative):
    return tuple(1 / (2 * size) if size else None for size in (positive, negative))


def judgement(gains, resolution):
    low, high = gains["ci_low"], gains["ci_high"]
    if low is None:
        return "undefined"
    if low > resolution:
        return "positive"
    if high < -resolution:
        return "negative"
    if low > 0 or high < 0:
        return "below_resolution"
    return "uncertain"


def assess_scope(folds, weights, site, name, losses, thresholds):
    points, resamples, counts = evaluate_scope(folds, weights, site)
    flip_steps = [steps(p, n) for p, n in counts]
    resolution = max(s for pair in flip_steps for s in pair if s is not None)
    scope_metrics, scope_gains, metric_summary = [], [], []
    for i, (fold, point, (p, n), (dpos, dneg)) in enumerate(zip(folds, points, counts, flip_steps, strict=True)):
        bacc_gain = point["bacc"][0] - point["bacc"][2]
        scope_gains.append(dict(seed=fold.seed, hospital=name, positive=p, negative=n, delta_pos=dpos,
                                delta_neg=dneg, delta_bacc=float(bacc_gain) if np.isfinite(bacc_gain) else None))
        for m, method in enumerate(METHODS):
            row = dict(seed=fold.seed, hospital=name, method=method, positive=p, negative=n, delta_pos=dpos,
                       delta_neg=dneg, threshold=thresholds[i][site, method], val_loss=losses[i][site, method])
            row.update({metric: float(values[m]) if np.isfinite(values[m]) else None for metric, values in point.items()})
            scope_metrics.append(row)

    report_metrics = {}
    for m, method in enumerate(METHODS):
        report_metrics[method] = {}
        for metric in ("bacc", "auroc", "brier", "val_loss"):
            values = [row[metric] for row in scope_metrics if row["method"] == method]
            draws = None
            if metric != "val_loss" and all(value is not None for value in values):
                draws = np.mean([row[metric][:, m] for row in resamples], axis=0)
            result = summary(values, draws)
            metric_summary.append(dict(hospital=name, method=method, metric=metric, **result))
            report_metrics[method][metric] = result

    bootstrap_gain = np.mean([row["bacc"][:, 0] - row["bacc"][:, 2] for row in resamples], axis=0)
    gain = summary([row["delta_bacc"] for row in scope_gains], bootstrap_gain)
    pos, neg = zip(*counts, strict=True)
    step_pos, step_neg = zip(*flip_steps, strict=True)

    def limits(values):
        present = [value for value in values if value is not None]
        return (min(present), max(present)) if present else (None, None)

    pos_min, pos_max = limits(step_pos)
    neg_min, neg_max = limits(step_neg)
    gain_record = dict(hospital=name, positive_min=min(pos), positive_max=max(pos), negative_min=min(neg),
                       negative_max=max(neg), delta_pos_min=pos_min, delta_pos_max=pos_max,
                       delta_neg_min=neg_min, delta_neg_max=neg_max,
                       resolution=resolution if gain["mean"] is not None else None,
                       **gain, judgement=judgement(gain, resolution))
    return dict(metrics=scope_metrics, gains=scope_gains, gain_summary=gain_record, metric_summary=metric_summary,
                report_metrics=report_metrics, bootstrap=bootstrap_gain)


def compare_hospitals(reports):
    pairs = list(combinations(reports, 2))
    available = sum(a["gain_summary"]["mean"] is not None and b["gain_summary"]["mean"] is not None for a, b in pairs)
    comparisons = []
    for a, b in pairs:
        values = [x["delta_bacc"] - y["delta_bacc"] if x["delta_bacc"] is not None and y["delta_bacc"] is not None else None
                  for x, y in zip(a["gains"], b["gains"], strict=True)]
        level = 1 - ALPHA / available if all(v is not None for v in values) else None
        result = summary(values, a["bootstrap"] - b["bootstrap"], 1 - level) if level is not None else summary(values)
        resolved = level is not None and (result["ci_low"] > 0 or result["ci_high"] < 0)
        comparisons.append(dict(hospital_a=a["gain_summary"]["hospital"], hospital_b=b["gain_summary"]["hospital"],
                                interval_level=level, **result, excludes_zero=bool(resolved)))
    return comparisons


def main():
    publish("running", "正在恢复原始医院归属并核对五次训练、验证与测试集划分。", completed=0, total=6)
    try:
        with np.load(CACHE, allow_pickle=False) as file:
            data = {key: file[key] for key in ("X", "y", "client", "partition", "seeds", "record_id")}
        folds, losses, thresholds, training, prediction_rows = [], [], [], [], []
        for i, seed in enumerate(data["seeds"]):
            publish("running", f"正在训练并锁定种子 {seed} 的三种方法，随后生成同一测试记录上的配对预测。",
                    completed=i, total=6)
            fold, per_scope_loss, cutoffs, budget, predicted = train_fold(data, i)
            folds.append(fold)
            losses.append(per_scope_loss)
            thresholds.append(cutoffs)
            training.extend(budget)
            prediction_rows.extend(predicted)
            print(f"Seed {seed}: all three methods matched and evaluated.", flush=True)

        publish("running", "五次配对训练完成。正在进行 1,000 次按医院与标签分层的记录级 Bootstrap。",
                completed=len(folds), total=6)
        weights, rejected = draw_weights(folds, BOOTSTRAPS, BOOTSTRAP_SEED)
        reports = [assess_scope(folds, weights, site, name, losses, thresholds) for site, name in SCOPES]
        comparisons = compare_hospitals(reports[:-1])
        OUT.mkdir(parents=True, exist_ok=True)
        for filename, collection in (("metrics", "metrics"), ("gains", "gains"), ("site_summary", "metric_summary")):
            write_csv(filename, [row for report in reports for row in report[collection]])
        write_csv("gain_summary", [r["gain_summary"] for r in reports])
        write_csv("h2", comparisons)
        write_csv("predictions", prediction_rows)
        write_csv("training", training)
        write_csv("bootstrap_gains", [
            dict(replicate=i + 1, **{name: float(r["bootstrap"][i]) if np.isfinite(r["bootstrap"][i]) else None
                 for r, name in zip(reports, ("cleveland", "hungarian", "switzerland", "long_beach_va", "pooled"), strict=True)})
            for i in range(BOOTSTRAPS)
        ])
        publish("complete", "五次真实医院配对划分和 1,000 次 Bootstrap 已完成。已生成逐院指标、协作收益森林图与 H2 院间对比。",
                completed=6, total=6, seeds=data["seeds"].tolist(), models=len(training), bootstrap=BOOTSTRAPS,
                rejected=rejected, scopes=[dict(gain=r["gain_summary"], metrics=r["report_metrics"]) for r in reports],
                h2=comparisons)
        print(f"Step 4 complete: {len(training)} method runs, {BOOTSTRAPS} valid resamples, {rejected} discarded draws.")
    except Exception:
        publish("failed", "Step 4 核验中断。请查看运行日志。")
        raise


if __name__ == "__main__":
    main()

