"""Batch prediction (test.csv) and single-purchase prediction (client interface)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import load_artifacts
from src.cleaning import clean_dataset
from src.data import load_data
from src.feature_engineering import feature_engineering
from src.split import split_XY
from src.utils import load_config, resolve_path


def predict_dataframe(df_raw, classifier, regressor, config, threshold, expected_columns=None) -> pd.DataFrame:
    """Predicts both tasks for every row: is_train=False, so cleaning never drops a purchase."""
    df_clean = clean_dataset(df_raw, config["cleaning"], is_train=False)
    df_eng = feature_engineering(df_clean, config["feature_engineering"])
    X, _, _, extras = split_XY(df_eng, config["columns"])

    if expected_columns:
        missing = [c for c in expected_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Required columns missing from the input data: {missing}")
        X = X[expected_columns]  # same column order as in training

    probs = classifier.predict_proba(X)[:, 1]
    decisions = (probs >= threshold).astype(int)

    # Keeps both answers coherent: a customer predicted not to return spends 0 €
    spend_if_returns = np.maximum(0.0, regressor.predict(X))
    spend = np.where(decisions == 1, spend_if_returns, 0.0)

    id_col = config["columns"]["extras"]["row_id"]
    row_ids = df_raw[id_col].values if id_col in df_raw.columns else np.arange(len(df_raw))

    return pd.DataFrame(
        {
            "ID": row_ids,
            "return_probability": probs,
            "repeat_purchase_90d": decisions,
            "spend_next_90d": spend,
            "spend_if_returns": spend_if_returns,
            "expected_value": probs * spend_if_returns,
        }
    )


def validate_submission(sub: pd.DataFrame, config: dict) -> None:
    """Checks that the submission has the format of sample_submission.csv"""
    ss_path = resolve_path(config["data"]["sample_submission"])
    if not ss_path.is_file():
        print(f"Warning: {ss_path} not found; submission not validated against sample_submission.")
        return
    ss = pd.read_csv(ss_path)
    if list(sub.columns) != list(ss.columns):
        raise ValueError(f"Submission columns {list(sub.columns)} != sample_submission {list(ss.columns)}")
    if len(sub) != len(ss):
        raise ValueError(f"Submission has {len(sub)} rows; sample_submission has {len(ss)}.")
    if not (sub["ID"].to_numpy() == ss["ID"].to_numpy()).all():
        raise ValueError("Submission IDs differ from sample_submission (or are in a different order).")
    if not sub["repeat_purchase_90d"].isin([0, 1]).all():
        raise ValueError("repeat_purchase_90d contains values outside {0, 1}.")


def run_batch_prediction(config_path=None, input_csv=None, variant=None) -> dict[str, Path]:
    """Writes the Kaggle submission and the regression predictions, with the saved models."""
    config = load_config(config_path)
    variant = variant or config["artifacts"]["predict_variant"]
    classifier, regressor, metadata = load_artifacts(config, variant)
    threshold = float(metadata["classification_threshold"])

    test_path = resolve_path(input_csv) if input_csv else resolve_path(config["data"]["test"])
    df_test = load_data(str(test_path))
    preds = predict_dataframe(
        df_test, classifier, regressor, config, threshold, metadata.get("expected_model_input_columns")
    )

    if len(preds) != len(df_test):
        raise RuntimeError(f"Integrity error: {len(df_test)} rows in but {len(preds)} rows out.")

    kaggle = preds[["ID", "repeat_purchase_90d"]]
    if input_csv is None:
        validate_submission(kaggle, config)

    out = config["outputs"]
    paths = {
        "kaggle_submission": resolve_path(out["kaggle_submission"]),
        "regression_returning_only": resolve_path(out["test_regression_predictions"]),
        "full_predictions": resolve_path(out["test_predictions_full"]),
    }
    if input_csv:  # another file must not overwrite the submission of test.csv
        paths = {name: p.with_name(f"{test_path.stem}_{p.name}") for name, p in paths.items()}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    kaggle.to_csv(paths["kaggle_submission"], index=False)
    # Only the rows predicted to return
    preds.loc[preds["repeat_purchase_90d"] == 1, ["ID", "repeat_purchase_90d", "spend_next_90d"]].to_csv(
        paths["regression_returning_only"], index=False
    )
    preds.to_csv(paths["full_predictions"], index=False)
    return paths


def load_single_purchase(config, input_path=None, row_id=None) -> pd.DataFrame:
    """One raw purchase, from a CSV/JSON file or from an ID of test.csv."""
    if input_path:
        path = resolve_path(input_path)
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            df = pd.DataFrame(data if isinstance(data, list) else [data])
        else:
            df = load_data(str(path))
        if len(df) != 1:
            raise ValueError(f"{path} must have exactly 1 purchase; it has {len(df)}.")
        return df

    id_col = config["columns"]["extras"]["row_id"]
    df_test = load_data(str(resolve_path(config["data"]["test"])))
    row = df_test[df_test[id_col] == row_id]
    if row.empty:
        raise ValueError(f"{id_col} {row_id} not found in {config['data']['test']}.")
    return row.reset_index(drop=True)


def predict_single_purchase(config_path=None, input_path=None, row_id=None, variant=None) -> dict:
    """Probability and decision of a repeat purchase, and the expected spend, for one purchase."""
    config = load_config(config_path)
    variant = variant or config["artifacts"]["predict_variant"]
    classifier, regressor, metadata = load_artifacts(config, variant)
    threshold = float(metadata["classification_threshold"])

    row_df = load_single_purchase(config, input_path, row_id)
    pred = predict_dataframe(
        row_df, classifier, regressor, config, threshold, metadata.get("expected_model_input_columns")
    ).iloc[0]

    cols = config["columns"]
    id_col = cols["extras"]["row_id"]
    prior = pd.to_numeric(row_df[cols["prior_purchase_count"]], errors="coerce").iloc[0]
    if pd.isna(prior):
        status = "unknown"
    elif prior == 0:
        status = "new_customer"
    else:
        status = "returning_customer"

    return {
        "ID": row_df[id_col].astype(object).iloc[0] if id_col in row_df else None,  # a new purchase may have no ID
        "customer_status": status,
        "return_probability": round(float(pred["return_probability"]), 4),
        "threshold_used": round(threshold, 4),
        "repeat_purchase_90d": int(pred["repeat_purchase_90d"]),
        "spend_next_90d_eur": round(float(pred["spend_next_90d"]), 2),  # 0 when the decision is "does not return"
        "spend_if_returns_eur": round(float(pred["spend_if_returns"]), 2),
        "expected_value_eur": round(float(pred["expected_value"]), 2),  # probability x spend if returns
    }
