import argparse
import pandas as pd
import warnings

from src.data import load_data
from datetime import datetime
from sklearn.exceptions import ConvergenceWarning

from src.cleaning import clean_dataset
from src.feature_engineering import feature_engineering
from src.split import split_dev_holdout, split_XY
from src.train import train_task
from src.explain import explain_global, explain_rows
from src.train import train_task, train_full, choose_threshold
from src.artifacts import update_metadata, save_task_model
from src.results import save_scores
from src.utils import load_config, resolve_path


warnings.filterwarnings("ignore", category=ConvergenceWarning)


def parse_args():
    parser = argparse.ArgumentParser(description="ETAI 2026/27: model training and comparison.")
    parser.add_argument("--final", action="store_true",
                        help="Final run: evaluate the dev model on the holdout (only once) and train the full version.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: the one in the project root).")
    return parser.parse_args()


def main():
    args = parse_args()

    # load the config with load_config(path): -> config dict

    config = load_config(args.config)

    # load the data from config[data]: -> dataset
    
    df = load_data(str(resolve_path(config["data"]["train"])))

    print(df.shape)

    # turn missing-value placeholders into NaN - config: placeholder tokens
    # turn impossible values into NaN: -> data - config: rules per column
    # map misspelled values to canonical categories: -> data - config: mappings
    # drop unneeded variables: -> data - config: columns_to_drop
    # drop duplicates: -> data - config: id - done now because two rows whose missing values use different placeholders become identical after cleaning
    seed = config["project"]["seed"]
    cleaning_config = config["cleaning"]
    df_clean = clean_dataset(df, cleaning_config, is_train = True)

    print(df_clean.shape)
    # feature engineering: -> data - config: features to create + categorical and numerical lists - only features that do not learn from the data can be created here
    engineering_config = config["feature_engineering"]
    df_eng = feature_engineering(df_clean, engineering_config )
    print(df_eng.shape)

    # split X from the targets: -> X, Y_reg, Y_class and extras if any - config: targets
    dev, holdout = split_dev_holdout(df_eng, config["validation"])
    dev = dev.reset_index(drop = True)
    holdout = holdout.reset_index(drop = True)
    X_dev,y_reg_dev, y_class_dev,  extras_dev = split_XY(dev, config["columns"])
    X_hd, y_reg_hd, y_class_hd, extras_hd = split_XY(holdout, config["columns"])

    print("dev:", X_dev.shape, "| holdout:", X_hd.shape)
    # lock the temporal test (X, Y, test dates) -> X_dev, Y_dev, X_test, Y_test - config: final test dates 
    # Pipelines for the classification and regression models: preprocessing (feature engineering + imputing), feature selection and model
    reg_mask = (y_class_dev == 1) & (y_reg_dev.notna())
    print("linhas de regressão:", reg_mask.sum() )

    date_col = extras_dev[config["columns"]["extras"]["date"]]

    results = {}
    results["classification"] = train_task(X_dev, y_class_dev, date_col, config, "classification", seed)
    results["regression"] = train_task(X_dev[reg_mask], y_reg_dev[reg_mask], date_col[reg_mask], config, "regression", seed)
    
    for task, res in results.items():
        print(f"\n--- {task} ---")
        print(pd.DataFrame(res["fold_metrics"]))
        print("fold_scores:", res["fold_scores"])

    # choose the threshold for the F1
    oof = results["classification"]["oof"]
    threshold, best_f1 = choose_threshold(oof["y_true"], oof["y_pred"])
    print(f"threshold = {threshold:.2f} | F1 = {best_f1:.3f}")

    # save the models
    for task, res in results.items():
        save_task_model(res["final_model"], task, config, "dev")

    update_metadata(config, "dev", classification_threshold=threshold, expected_model_input_columns= list(X_dev.columns) )

    # save the outputs of each run in a csv for comparisons
    run = datetime.now().strftime("%Y-%m-%d %H:%M")      # once, for both rows
    rows = []

    for task, res in results.items():
        task_cfg = config["tasks"][task]
        prep, anomaly, sel, model_cfg = (task_cfg["preprocessing"], task_cfg["anomaly"],
                                         task_cfg["feature_selection"], task_cfg["model"])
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

        # the folds of the main metric (for the statistical test between runs)
        for i, score in enumerate(res["fold_scores"]):
            row[f"fold_{i + 1}"] = score

        # the mean of each metric: for the model, with the floor (dummy) next to it
        for name, value in means.items():
            row[name] = value
        for name, value in floor.items():
            row[f"floor_{name}"] = value

        rows.append(row)

    save_scores(str(resolve_path(config["outputs"]["scoreboard"])), rows)
    print(f"Scoreboard: {len(rows)} linhas acrescentadas a {config['outputs']['scoreboard']}")

    # final run: only after the dev models and the metadata have been saved
    if args.final:
        from src.evaluate import evaluate_holdout
        evaluate_holdout(args.config)                                 # 1) holdout, only once, with the dev model
        train_full(config, dev, holdout, results, seed)    # 2) full version for Kaggle and the client



    # then we retrain the model on the whole dev set and test it on the part we held out

    # here the config must hold the search spaces for each model, the imputation methods for each variable type, the scalers, the active classification and regression models
    # it must also say where the folds start and end (inner and outer), the selection metric and the other metrics

    # at the end we save the best models - the config must hold the path to save them





    # notes:
      # For each pipeline:
       # """for each outer fold (3):
            #outer_train, outer_val = ...
            #Optuna: for each trial
                #tries some hyperparameters
                #trial score = mean over the 3 inner folds (which are INSIDE outer_train)
            #best hyperparameters -> train on the whole outer_train
            #evaluate on outer_val -> 1 score
        #mean of the 3 outer scores = honest estimate"""

    #def train_task(X, y, config, task):
    # 0. read the part of the config for this task
    #    task_cfg = config[task]   -> model, search space, metrics, selection_metric

    # 1. build the pipeline (not yet fitted)
    #    build_pipeline(config, task) -> Pipeline(preprocessing -> selection -> model)

    # 2. create the splitters
    #    outer_cv = TimeSeriesSplit(n_splits = config[...]["outer_splits"])
    #    inner_cv = TimeSeriesSplit(n_splits = config[...]["inner_splits"])

    # 3. NESTED CV - honest estimate
    #    for each (train_idx, val_idx) in outer_cv.split(X):
    #        X_tr, y_tr = X[train_idx], y[train_idx]
    #        X_val, y_val = X[val_idx], y[val_idx]
    #
    #        best_params = tune(pipeline, X_tr, y_tr, inner_cv, search_space, n_trials)
    #        model = pipeline with best_params, fitted on X_tr
    #        save: scores on X_val, best_params, selected features, predictions on X_val

    # 4. FINAL MODEL
    #    best_params = tune(pipeline, X, y, inner_cv, ...)   # now on the whole dev set
    #    final_model = pipeline with best_params, fitted on X

    # 5. return the dictionary

# Explainability

explain_config = config.get("explain") or {}

if explain_config.get("enabled", False):

    print(
        "\nExplaining the final model ... "
        "(permutation importance refits it on each fold)",
        flush=True
    )

    explain_dir = os.path.join(
        config.get("output", {}).get("results_dir", "results"),
        f"explain_{run}"
    )

    # Global explanations
    explanations = explain_global(
        pipeline, X_dev, y_dev, cv, config, explain_dir
    )

    # Local explanations
    id_column = config["diagnostics"]["id_column"]

    ids = df_clean.loc[X_dev.index, id_column]

    rows = X_dev[
        ids.isin(explain_config.get("ids") or []).to_numpy()
    ].copy()

    rows.index = ids.loc[rows.index]

    explanations += explain_rows(
        pipeline, X_dev, rows, config, explain_dir
    )

    print(explanations)

    report += explanations

    # Save final report
   
if __name__ == "__main__":
    main()