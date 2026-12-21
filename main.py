"""Trains and compares the models of both tasks.

Usage (from the project root):
    python main.py            # nested CV of the configuration in config.yaml
    python main.py --final    # the same, then the holdout check, the full models and their explanations
"""

import argparse
import warnings
from datetime import datetime

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.artifacts import save_task_model, update_metadata
from src.cleaning import clean_dataset
from src.data import load_data
from src.feature_engineering import feature_engineering
from src.results import save_run, save_scores
from src.split import split_dev_holdout, split_XY
from src.train import choose_threshold, final_oof_probabilities, train_full, train_task
from src.utils import load_config, resolve_path

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def parse_args():
    parser = argparse.ArgumentParser(description="ETAI 2026/27: model training and comparison.")
    parser.add_argument(
        "--final",
        action="store_true",
        help="Final run: evaluate the dev model on the holdout (only once) and train the full version.",
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: the one in the project root).")
    return parser.parse_args()


def main():
    args = parse_args()

    config = load_config(args.config)
    df = load_data(str(resolve_path(config["data"]["train"])))

    print("raw data:", df.shape)

    seed = config["project"]["seed"]
    df_clean = clean_dataset(df, config["cleaning"], is_train=True)
    print("after cleaning:", df_clean.shape)

    # Only row-wise features here: anything that learns from the data belongs to the model pipeline
    df_eng = feature_engineering(df_clean, config["feature_engineering"])
    print("after feature engineering:", df_eng.shape)

    # The holdout is only used in --final
    dev, holdout = split_dev_holdout(df_eng, config["validation"])
    dev = dev.reset_index(drop=True)
    X_dev, y_reg_dev, y_class_dev, extras_dev = split_XY(dev, config["columns"])

    print("dev:", X_dev.shape, "| holdout rows:", len(holdout))

    # The regression only learns from customers who returned and whose spend is known
    reg_mask = (y_class_dev == 1) & (y_reg_dev.notna())
    print("regression rows:", reg_mask.sum())

    date_col = extras_dev[config["columns"]["extras"]["date"]]

    results = {}
    results["classification"] = train_task(X_dev, y_class_dev, date_col, config, "classification", seed)
    results["regression"] = train_task(
        X_dev[reg_mask], y_reg_dev[reg_mask], date_col[reg_mask], config, "regression", seed
    )

    for task, res in results.items():
        print(f"\n--- {task} ---")
        print(pd.DataFrame(res["fold_metrics"]))
        print("fold_scores:", res["fold_scores"])

    # The F1 threshold comes from out-of-fold predictions of the final configuration
    oof = final_oof_probabilities(X_dev, y_class_dev, results["classification"])
    threshold, best_f1 = choose_threshold(oof["y_true"], oof["y_pred"])
    print(f"threshold = {threshold:.2f} | F1 = {best_f1:.3f}")

    for task, res in results.items():
        save_task_model(res["final_model"], task, config, "dev")

    update_metadata(config, "dev", classification_threshold=threshold, expected_model_input_columns=list(X_dev.columns))

    # One scoreboard row per task, so that runs can be compared
    run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # one id for both rows
    rows = []

    for task, res in results.items():
        task_cfg = config["tasks"][task]
        prep, anomaly, sel, model_cfg = (
            task_cfg["preprocessing"],
            task_cfg["anomaly"],
            task_cfg["feature_selection"],
            task_cfg["model"],
        )
        means = pd.DataFrame(res["fold_metrics"]).mean()
        floor = pd.DataFrame(res["floor_metrics"]).mean()

        row = {
            "run": run,
            "task": task,
            "model": model_cfg["type"],
            "log_target": model_cfg.get("log_target", False) if task == "regression" else "",
            "imputer": prep["numeric_imputer"]["name"],
            "imputer_params": str(prep["numeric_imputer"].get("params", {})),
            "scaler": prep["scaler"],
            "categorical_scaler": prep.get("categorical_scaler", ""),
            "encoder": prep["encoder"],
            "feature_selection": sel["method"] if sel["enabled"] else "none",
            "anomaly": anomaly["method"] if anomaly["enabled"] else "none",
            "tuned": task_cfg["tune"],
            "n_trials": config["tuning"]["n_trials"] if task_cfg["tune"] else 0,
            "metric": task_cfg["metric"],
        }

        # score of each fold on the main metric, to compare runs fold by fold
        for i, score in enumerate(res["fold_scores"]):
            row[f"fold_{i + 1}"] = score

        # mean of each metric, with the dummy floor next to it
        for name, value in means.items():
            row[name] = value
        for name, value in floor.items():
            row[f"floor_{name}"] = value

        rows.append(row)

    save_scores(str(resolve_path(config["outputs"]["scoreboard"])), rows)
    report = save_run(str(resolve_path(config["outputs"]["runs_dir"])), run, config, results, threshold, best_f1)
    print(f"Run report: {report}")
    print(f"Scoreboard: {len(rows)} rows added to {config['outputs']['scoreboard']}")

    # Needs the dev models and metadata saved above
    if args.final:
        from src.evaluate import evaluate_holdout

        evaluate_holdout(args.config)  # dev models, never trained on the holdout
        train_full(config, df_eng, results, seed)  # models used by predict.py and client.py
        if config["explain"]["enabled"]:
            from src.explain import explain_full

            task_data = {"classification": (X_dev, y_class_dev), "regression": (X_dev[reg_mask], y_reg_dev[reg_mask])}
            explain_full(config, task_data, results, extras_dev)


if __name__ == "__main__":
    main()
