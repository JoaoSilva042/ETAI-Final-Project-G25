import os

import pandas as pd
import yaml

from src.train import selected_features


def save_scores(path, rows):

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame(rows)], ignore_index=True)
    runs.to_csv(path, index=False)
    return runs


def format_task(task, config, res):
    task_cfg = config["tasks"][task]
    lines = [f" -----{task} ----", yaml.safe_dump(task_cfg, sort_keys=False, allow_unicode=True).strip(), ""]

    for i, (score, params, metrics, features) in enumerate(
        zip(res["fold_scores"], res["fold_params"], res["fold_metrics"], res["fold_features"])
    ):
        lines.append(f"fold {i + 1}: {task_cfg['metric']} = {score:.4f} | {len(features)} features")
        lines.append(f"  params: {params}")
        lines.append("  " + " | ".join(f"{name} = {value:.4f}" for name, value in metrics.items()))

    means = pd.DataFrame(res["fold_metrics"])
    floor = pd.DataFrame(res["floor_metrics"]).mean()
    lines.append("")
    lines.append(pd.DataFrame({"mean": means.mean(), "std": means.std(), "floor (dummy)": floor}).round(4).to_string())
    lines.append("")
    lines.append(f"final params: {res['final_params']}")
    final_features = selected_features(res["final_model"])
    lines.append(f"final model features ({len(final_features)}): {final_features}")
    return "\n".join(lines)


def save_run(runs_dir, run, config, results, threshold, best_f1):
    os.makedirs(runs_dir, exist_ok=True)
    path = os.path.join(runs_dir, f"run_{run}.txt")
    header = [
        f"Run: {run}",
        f"n_trials: {config['tuning']['n_trials']} | seed: {config['project']['seed']}",
        f"classification threshold (OOF): {threshold:.2f} | F1 = {best_f1:.4f}",
        "",
    ]
    body = [format_task(task, config, res) + "\n" for task, res in results.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + body))
    return path
