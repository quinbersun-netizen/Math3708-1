"""Run Step 2 checks and keep the existing project progress page current."""
import csv
import json
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from classification import FIXED_RESULTS, THRESHOLD, balanced_accuracy
from training import ClientData, Config, batch_lengths, fit, predict_probability

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/step1/prepared.npz"
OUT = FIXED_RESULTS / "step2"
REPORT = ROOT / "progress.html"
RATES = (0.025, 0.075, 0.15)
CONFIG = Config(rounds=30, local_epochs=2, batch_size=32, learning_rate=RATES[0], l2=0.01, seed=42)
CLIENT_NAMES = ("Cleveland", "Hungarian", "Switzerland", "Long Beach VA")
METHOD_NAMES = {
    "local": "Local-only",
    "central": "Centralized · 同预算",
    "fedavg": "FedAvg",
    "limit": "Centralized · 收敛参照",
}
TOLERANCE = 1e-6


def load_data():
    with np.load(CACHE, allow_pickle=False) as file:
        return {key: file[key] for key in ("X", "y", "client", "partition", "seeds")}


def natural_clients(data, index):
    X, y = data["X"][index], data["y"]
    parts = data["partition"][index]
    clients = []
    for site in range(4):
        train, val = ((data["client"] == site) & (parts == code) for code in (0, 1))
        clients.append(ClientData(site, X[train], y[train], X[val], y[val]))
    return clients


def balanced_clients(data, index):
    """Make four same-sized clients with identical label rates out of training and validation pools."""
    seed = int(data["seeds"][index])
    rng = np.random.default_rng(seed)
    y, X, parts = data["y"], data["X"][index], data["partition"][index]
    pools = []
    for code in (0, 1):
        classes = [rng.permutation(np.flatnonzero((parts == code) & (y == label))) for label in (0, 1)]
        pools.append([group[:len(group) // 4 * 4].reshape(4, -1) for group in classes])
    clients = []
    for site in range(4):
        train, val = (np.r_[negative[site], positive[site]] for negative, positive in pools)
        clients.append(ClientData(site, X[train], y[train], X[val], y[val]))
    return clients


def full_batch_gate(data):
    records = []
    for index, seed in enumerate(data["seeds"]):
        clients = balanced_clients(data, index)
        n = sum(len(c.y_train) for c in clients)
        class_sizes = {(len(c.y_train), int(c.y_train.sum())) for c in clients}
        if len(class_sizes) != 1:
            raise AssertionError("The numerical fixture is not balanced")
        config = replace(CONFIG, seed=int(seed), local_epochs=1, full_batch=True, learning_rate=0.15)
        rules = ("fedavg", "central")
        fed, central = [fit(clients, method, config, keep_trajectory=True) for method in rules]
        for step, (a, b) in enumerate(zip(fed.trajectory, central.trajectory, strict=True)):
            fa, ca = fed.rounds[step], central.rounds[step]
            if fa["samples"] != ca["samples"] or fa["samples"] != step * n:
                raise AssertionError("The numerical gate exposures differ")
            if (fa["steps"], ca["steps"]) != (step * len(clients), step):
                raise AssertionError("Unexpected full-batch optimizer call counts")
            error = float(np.abs(a - b).max())
            if not error < TOLERANCE:
                raise AssertionError(f"Seed {seed}, round {step}: max parameter error {error}")
            records.append(dict(seed=int(seed), round=step, max_param_error=error, train_n=n,
                                samples_each=fa["samples"], fed_steps=fa["steps"], central_steps=ca["steps"]))
    return records


def tune(clients, method, config):
    candidates = [(rate, fit(clients, method, replace(config, learning_rate=rate))) for rate in RATES]
    selected = min(candidates, key=lambda trial: trial[1].rounds[-1]["val_loss"])
    return selected, candidates


def assert_matched_budget(clients, results, config):
    steps_per_epoch = sum(len(batch_lengths(len(c.y_train), config.batch_size)) for c in clients)
    samples_per_epoch = sum(len(c.y_train) for c in clients)
    for method in ("fedavg", "central", "local"):
        for entry in results[method][1].rounds:
            epochs = entry["round"] * config.local_epochs
            if (entry["steps"], entry["samples"]) != (steps_per_epoch * epochs, samples_per_epoch * epochs):
                raise AssertionError(f"{method}: incorrect budget at round {entry['round']}")


def run_seed(data, index):
    seed = int(data["seeds"][index])
    clients = natural_clients(data, index)
    config = replace(CONFIG, seed=seed)
    results, trials = {}, []
    for method in ("local", "central", "fedavg"):
        selected, candidates = tune(clients, method, config)
        results[method] = selected
        for rate, result in candidates:
            trials.append(dict(seed=seed, method=method, learning_rate=rate, chosen=rate == selected[0],
                               end_val_loss=result.rounds[-1]["val_loss"]))
    assert_matched_budget(clients, results, config)

    # Run the longer reference at the selected pooled rate and restore the best validation checkpoint.
    rate = results["central"][0]
    longer = replace(config, rounds=240, learning_rate=rate, patience=20, min_delta=1e-5)
    results["limit"] = (rate, fit(clients, "central", longer))

    summary = dict(seed=seed, models=[], thresholds=[], series={})
    logs, thresholds = [], []
    for method, (rate, result) in results.items():
        end = result.rounds[-1]
        summary["models"].append(dict(method=METHOD_NAMES[method], rate=rate, steps=end["steps"],
                                      samples=end["samples"], epochs=end["equivalent_epochs"],
                                      loss=result.rounds[result.checkpoint_round]["val_loss"],
                                      checkpoint=result.checkpoint_round, stop=result.stop_reason))
        summary["series"][method] = [[row["equivalent_epochs"], row["val_loss"]] for row in result.rounds]
        parameters = result.parameters if method == "local" else np.repeat(result.parameters, len(clients), axis=0)
        validation = [(c.y_val, predict_probability(c.x_val, theta))
                      for c, theta in zip(clients, parameters, strict=True)]
        if method == "local":
            groups = zip((c.client for c in clients), validation, strict=True)
        else:
            labels, scores = zip(*validation, strict=True)
            groups = [("pooled", (np.concatenate(labels), np.concatenate(scores)))]
        for scope, (y, probability) in groups:
            positive = int(y.sum())
            entry = dict(seed=seed, method=method, scope=scope, cutoff=THRESHOLD,
                         balanced_accuracy=balanced_accuracy(y, probability), positive=positive, negative=len(y) - positive)
            thresholds.append(entry)
            label = "合并验证集" if scope == "pooled" else CLIENT_NAMES[scope]
            summary["thresholds"].append(entry | {"method": METHOD_NAMES[method], "scope": label})
        for row in result.rounds:
            logs.append(dict(seed=seed, method=method, learning_rate=rate, **{
                key: value for key, value in row.items() if key not in ("cosines", "client_diagnostics")
            }, **{f"cosine_{a}-{b}": row["cosines"].get(f"{a}-{b}")
                  for a in range(4) for b in range(a + 1, 4)},
                client_diagnostics=json.dumps(row["client_diagnostics"], separators=(",", ":")),
                checkpoint=row["round"] == result.checkpoint_round))
    return summary, logs, trials, thresholds


def write_csv(name, rows):
    path = OUT / name
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def report(state, message, **payload):
    data = dict(state=state, message=message,
                updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="minutes"), **payload)
    html = REPORT.read_text(encoding="utf-8-sig")
    block = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html, changes = re.subn(r'(<script id="step2-data" type="application/json">).*?(</script>)',
                           lambda m: m[1] + block + m[2], html, count=1, flags=re.S)
    if changes != 1:
        raise RuntimeError("Step 2 progress section missing in progress.html")
    temp = REPORT.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(REPORT)


def main():
    report("running", "训练模块就绪。正在检查均衡四客户的全批量参数轨迹。")
    try:
        data = load_data()
        check = full_batch_gate(data)
        max_error = max(row["max_param_error"] for row in check)
        summaries, logs, trials, thresholds = [], [], [], []
        for index, seed in enumerate(data["seeds"]):
            report("running", f"全批量等价核验已通过（最大误差 {max_error:.2e}）。正在核对种子 {seed} 的训练预算、阈值与日志。",
                   completed=index, total=len(data["seeds"]))
            summary, rows, candidates, selections = run_seed(data, index)
            summaries.append(summary)
            logs.extend(rows)
            trials.extend(candidates)
            thresholds.extend(selections)

        OUT.mkdir(parents=True, exist_ok=True)
        write_csv("full_batch_equivalence.csv", check)
        write_csv("rounds.csv", logs)
        write_csv("trials.csv", trials)
        write_csv("thresholds.csv", thresholds)
        report("complete", "共享训练框架、预算对齐、固定 0.5 分类与全批量等价核验均已完成。",
               error=max_error, gate_seeds=len(data["seeds"]), gate_rounds=CONFIG.rounds,
               rounds=CONFIG.rounds, local_epochs=CONFIG.local_epochs, batch_size=CONFIG.batch_size,
               l2=CONFIG.l2, rates=RATES, seeds=summaries)
        print(f"Full batch parameter gate: max error {max_error:.3e}; {len(check)} snapshots.")
        print(f"Budget matched exactly across {len(summaries)} seeds. Wrote {len(logs)} round rows.")
    except Exception:
        report("failed", "Step 2 核验中断。请查看运行日志并重新执行 Step 2。")
        raise


if __name__ == "__main__":
    main()

