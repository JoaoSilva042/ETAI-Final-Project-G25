from src.validation import expanding_window_splits
from src.tuning import inner_splits
from src.models.factory import build_pipeline
from src.tuning import tune, inner_splits
from sklearn.metrics import get_scorer
from sklearn.base import clone

import pandas as pd

def train_task(X, y, dates, config, task, seed):
    v = config["validation"]
    dates = pd.to_datetime(dates)

    outer = expanding_window_splits(dates, v["outer"]["validation_starts"],
                                    v["outer"]["validation_months"], v["horizon_days"])
    pipeline = build_pipeline(X, config, task, seed)

    scorer = get_scorer(config["tuning"]["metric"][task])

    fold_scores, fold_params = [], []


    for i, ((tr,va), start) in enumerate(zip(outer, v["outer"]["validation_starts"])):  
        
        X_tr, y_tr, d_tr = X.iloc[tr], y.iloc[tr], dates.iloc[tr]   
        X_va, y_va = X.iloc[va], y.iloc[va]
        print(f"fold {i + 1}: treino {d_tr.min().date()} → {d_tr.max().date()} ({len(X_tr)}) | "
              f"validação começa em {start} ({len(X_va)})")

        splits = inner_splits(d_tr, start, config)
        print("   inner:", [(len(a), len(b)) for a, b in splits])

        best_params, _ = tune(pipeline, X_tr, y_tr, splits, config, task)
        print("   best:", best_params)

        model = clone(pipeline).set_params(** best_params)
        model.fit(X_tr,y_tr)
        score = scorer(model,X_va,y_va)
        print(f"   score na validação do outer: {score:.3f}")

        fold_scores.append(score)
        fold_params.append(best_params)

    
    return {"fold_scores": fold_scores, "fold_params": fold_params}