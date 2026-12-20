from src.validation import expanding_window_splits
from src.tuning import inner_splits
from src.models.factory import build_pipeline
from src.tuning import tune, inner_splits
from sklearn.metrics import get_scorer
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import f1_score
import json
import numpy as np

import pandas as pd

from src.artifacts import save_task_model, update_metadata, variant_dir
from src.split import split_XY

def selected_features(model):
    names = model.named_steps["prep"].get_feature_names_out()
    if "anomaly" in model.named_steps:
        names = model.named_steps["anomaly"].get_feature_names_out(names)

    if "select" not in model.named_steps:       # is there no selection step?
        return list(names)                    # then all features were used
    mask =  model.named_steps["select"].get_support()                           # the selector's mask
    return list(names[mask])                       # only the names where the mask is True

def train_task(X, y, dates, config, task, seed):
    v = config["validation"]
    dates = pd.to_datetime(dates)

    outer = expanding_window_splits(dates, v["outer"]["validation_starts"],
                                    v["outer"]["validation_months"], v["horizon_days"])
    pipeline = build_pipeline(X, config, task, seed)

    scorer = get_scorer(config["tasks"][task]["metric"])

    fold_scores, fold_params = [], []

    fold_metrics = []

    oof = []

    fold_features = []

    floor_metrics = []

    metric_names = config["evaluation"]["metrics"][task]
    scorers = {name: get_scorer(name) for name in metric_names}

    for i, ((tr,va), start) in enumerate(zip(outer, v["outer"]["validation_starts"])):  
        
        X_tr, y_tr, d_tr = X.iloc[tr], y.iloc[tr], dates.iloc[tr]   
        X_va, y_va = X.iloc[va], y.iloc[va]
        print(f"fold {i + 1}: training {d_tr.min().date()} -> {d_tr.max().date()} ({len(X_tr)}) | "
              f"validation starts in {start} ({len(X_va)})")

        splits = inner_splits(d_tr, start, config)
        print("   inner:", [(len(a), len(b)) for a, b in splits])

        best_params, _ = tune(pipeline, X_tr, y_tr, splits, config, task)
        print("   best:", best_params)

        model = clone(pipeline).set_params(** best_params)
        model.fit(X_tr,y_tr)
        score = scorer(model,X_va,y_va)
        
        print(f"   score na validação do outer: {score:.3f}")
        metrics = {name: s(model,X_va,y_va) for name, s in scorers.items()}
        fold_metrics.append(metrics)

        if task == "classification":
            y_pred = model.predict_proba(X_va)[:, 1]
        else:
            y_pred = model.predict(X_va)

        if task == "classification":
            dummy = DummyClassifier(strategy="most_frequent")
        else:
            dummy = DummyRegressor(strategy="mean")

        
        dummy.fit(X_tr,y_tr)
        floor_metrics.append({name:s(dummy,X_va,y_va) for name, s in scorers.items()})
        

        oof.append(pd.DataFrame({
            "fold": i+1,          
            "y_true": y_va.values,
            "y_pred": y_pred,
        }))

        fold_features.append(selected_features(model))

        fold_scores.append(score)

        fold_params.append(best_params)


    final_splits = inner_splits(dates, v["holdout_start"], config)
    print("final inner:", [(len(a), len(b)) for a, b in final_splits])

    final_params, _ = tune(pipeline, X, y, final_splits, config, task)
    print("final best:", final_params)

    final_model = clone(pipeline).set_params(** final_params)
    final_model.fit(X,y)


    
    return {"fold_scores": fold_scores, "fold_params": fold_params, "oof": pd.concat(oof, ignore_index=True), "fold_features": fold_features, "final_params": final_params, "final_model": final_model, "fold_metrics": fold_metrics, "floor_metrics": floor_metrics, "outer_splits": outer,}




def final_oof_probabilities(X, y, result):
    # Out-of-fold probabilities of the FINAL configuration, used to choose the F1 threshold.
    # The fold models in train_task each have their own hyperparameters; the threshold must come
    # from models with the same hyperparameters as the final model (final_params).
    # clone() gives an unfitted copy of the final pipeline that keeps those hyperparameters.
    parts = []
    for tr, va in result["outer_splits"]:
        model = clone(result["final_model"]).fit(X.iloc[tr], y.iloc[tr])
        parts.append(pd.DataFrame({"y_true": y.iloc[va].values,
                                   "y_pred": model.predict_proba(X.iloc[va])[:, 1]}))
    return pd.concat(parts, ignore_index=True)


def choose_threshold(y_true, y_prob):
    # candidate thresholds: a fixed grid plus the quantiles of the probabilities themselves,
    # so the search still works when a model's probabilities sit in a narrow band
    thresholds = np.unique(np.concatenate([np.arange(0.05, 0.96, 0.01),
                                           np.quantile(y_prob, np.linspace(0.01, 0.99, 99))]))
    scores = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]       
    best = np.argmax(scores)                             
    return float(thresholds[best]), float(scores[best])


def train_full(config, full, results, seed):
    # Refit each task on all the cleaned rows (dev + the 90-day gap + holdout), with the same parameters,
    # and save the "full" variant. The gap only matters for evaluation; this model is not evaluated again.
    full = full.reset_index(drop=True)
    X, y_reg, y_cls, _ = split_XY(full, config["columns"])

    # The threshold and the expected columns are the dev ones: copy the metadata
    dev_meta = json.loads((variant_dir(config, "dev") / "metadata.json").read_text(encoding="utf-8"))

    for task in ("classification", "regression"):
        if task == "classification":
            X_t, y_t = X, y_cls
        else:
            mask = (y_cls == 1) & y_reg.notna()  # only customers who returned and have a known spend, as in dev
            X_t, y_t = X[mask], y_reg[mask]

        if list(X_t.columns) != dev_meta["expected_model_input_columns"]:
            raise ValueError("Full-data columns differ from the dev columns.")

        model = build_pipeline(X_t, config, task, seed).set_params(**results[task]["final_params"])
        model.fit(X_t, y_t)
        save_task_model(model, task, config, "full")
        print(f"[{task}] full model fitted on {len(X_t)} rows")

    update_metadata(config, "full", **{k: v for k, v in dev_meta.items() if k != "library_versions"})