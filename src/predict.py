# Inferência em batch (test.csv) e previsão unitária para a interface de cliente.
from __future__ import annotations

from functools import lru_cache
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
    # Classificação + regressão condicional (opção A), preservando todas as linhas
    # No teste a limpeza não remove linhas (is_train=False): cada linha tem de ter previsão
    df_clean = clean_dataset(df_raw, config["cleaning"], is_train=False)
    df_eng = feature_engineering(df_clean, config["feature_engineering"])
    X, _, _, extras = split_XY(df_eng, config["columns"])

    if expected_columns:
        missing = [c for c in expected_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Required columns missing from the input data: {missing}")
        X = X[expected_columns]  # mesma ordem de colunas que no treino

    probs = classifier.predict_proba(X)[:, 1]
    decisions = (probs >= threshold).astype(int)

    # Gasto "se voltar" para todas as linhas; para ser coerente, previsto 0 -> gasto 0 €
    spend_if_returns = np.maximum(0.0, regressor.predict(X))
    spend = np.where(decisions == 1, spend_if_returns, 0.0)

    id_col = config["columns"]["extras"]["row_id"]
    row_ids = df_raw[id_col].values if id_col in df_raw.columns else np.arange(len(df_raw))

    return pd.DataFrame({
        "ID": row_ids,
        "return_probability": probs,
        "repeat_purchase_90d": decisions,
        "spend_next_90d": spend,
        "spend_if_returns": spend_if_returns,
        "expected_value": probs * spend_if_returns,
    })


def validate_submission(sub: pd.DataFrame, config: dict) -> None:
    # Confirma que a submissão tem o formato do sample_submission.csv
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
    # Gera a submissão Kaggle e as previsões de regressão para o test.csv
    config = load_config(config_path)
    variant = variant or config["artifacts"]["predict_variant"]
    classifier, regressor, metadata = load_artifacts(config, variant)
    threshold = float(metadata["classification_threshold"])

    test_path = resolve_path(input_csv) if input_csv else resolve_path(config["data"]["test"])
    df_test = load_data(str(test_path))
    preds = predict_dataframe(df_test, classifier, regressor, config, threshold,
                              metadata.get("expected_model_input_columns"))

    if len(preds) != len(df_test):
        raise RuntimeError(f"Integrity error: {len(df_test)} rows in but {len(preds)} rows out.")

    # 1. Submissão oficial do Kaggle: (ID, repeat_purchase_90d)
    kaggle = preds[["ID", "repeat_purchase_90d"]]
    validate_submission(kaggle, config)

    out = config["outputs"]
    paths = {
        "kaggle_submission": resolve_path(out["kaggle_submission"]),
        "regression_returning_only": resolve_path(out["test_regression_predictions"]),
        "full_predictions": resolve_path(out["test_predictions_full"]),
    }
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    kaggle.to_csv(paths["kaggle_submission"], index=False)
    # 2. Regressão só para as linhas previstas como "volta" (formato pedido no enunciado)
    preds.loc[preds["repeat_purchase_90d"] == 1, ["ID", "repeat_purchase_90d", "spend_next_90d"]] \
        .to_csv(paths["regression_returning_only"], index=False)
    # 3. Tabela completa, com todas as linhas
    preds.to_csv(paths["full_predictions"], index=False)
    return paths


# ----------------------------------------------------------------------------------------------
# Interface de cliente: uma compra nova
# ----------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_history(train_path: str) -> pd.DataFrame:
    # Histórico de compras (train.csv bruto) ordenado por cliente e data; lido uma só vez
    df = pd.read_csv(train_path, low_memory=False)
    df["_dt"] = pd.to_datetime(df["purchase_date"], errors="coerce")
    df = df.dropna(subset=["_dt", "customer_id"])
    return df.sort_values(["customer_id", "_dt", "ID"]).reset_index(drop=True)


def _num(x, default=np.nan) -> float:
    return float(x) if pd.notna(x) else default


def _new_customer_features() -> dict:
    # Cliente sem compras anteriores: contagens e gastos a 0, o resto fica NaN (o imputer trata)
    return {
        "days_since_previous_purchase": np.nan, "customer_tenure_days": 0.0,
        "prior_purchase_count": 0.0, "prior_total_spend": 0.0,
        "prior_mean_purchase_value": np.nan, "prior_std_purchase_value": np.nan,
        "prior_min_purchase_value": np.nan, "prior_max_purchase_value": np.nan,
        "prior_mean_gap_days": np.nan, "prior_std_gap_days": np.nan,
        **{f"{k}_{w}d": 0.0 for w in (30, 90, 180, 365) for k in ("purchase_count", "spend")},
    }


def _returning_customer_features(hist: pd.DataFrame, purchase_date: pd.Timestamp, amount_col: str) -> dict:
    # Atualiza as features a partir da ÚLTIMA compra conhecida do cliente (âncora).
    # O train.csv não tem todo o histórico real de cada cliente, por isso recontar as compras
    # daria valores diferentes dos usados no treino; ancorar na última linha mantém-nos coerentes.
    last = hist.iloc[-1]
    gap = float((purchase_date - last["_dt"]).days)
    last_amount = _num(last[amount_col], 0.0)

    # Se a âncora tiver NaN, recorre-se ao que se consegue calcular com as linhas do ficheiro
    count = _num(last["prior_purchase_count"], float(len(hist) - 1)) + 1
    total = _num(last["prior_total_spend"], float(hist[amount_col].iloc[:-1].sum())) + last_amount
    tenure = _num(last["customer_tenure_days"], float((last["_dt"] - hist["_dt"].iloc[0]).days)) + gap

    feats = {
        "days_since_previous_purchase": gap,
        "customer_tenure_days": tenure,
        "prior_purchase_count": count,
        "prior_total_spend": total,
        "prior_mean_purchase_value": total / count,
        "prior_std_purchase_value": _num(last["prior_std_purchase_value"]),  # aproximação
        "prior_min_purchase_value": min(_num(last["prior_min_purchase_value"], last_amount), last_amount),
        "prior_max_purchase_value": max(_num(last["prior_max_purchase_value"], last_amount), last_amount),
        "prior_mean_gap_days": (tenure - gap) / (count - 1) if count > 1 else np.nan,
        "prior_std_gap_days": _num(last["prior_std_gap_days"]),  # aproximação
    }
    # Janelas móveis: calculadas com as compras que existem no ficheiro
    amounts = pd.to_numeric(hist[amount_col], errors="coerce").fillna(0.0)
    for w in (30, 90, 180, 365):
        in_win = hist["_dt"] >= purchase_date - pd.Timedelta(days=w)
        feats[f"purchase_count_{w}d"] = float(in_win.sum())
        feats[f"spend_{w}d"] = float(amounts[in_win].sum())
    return feats


def build_single_purchase_row(purchase_data: dict, config: dict) -> tuple[pd.DataFrame, str]:
    # Constrói uma linha "bruta" (como no test.csv) para uma compra nova
    cols = config["columns"]["extras"]
    amount_col = config["columns"]["amount"]
    targets = {config["columns"]["classification_target"], config["columns"]["regression_target"]}

    hist_all = _load_history(str(resolve_path(config["data"]["train"])))
    raw_cols = [c for c in hist_all.columns if c not in targets and c != "_dt"]

    unknown = [k for k in purchase_data if k not in raw_cols]
    if unknown:
        raise ValueError(f"Unknown fields: {unknown}. Valid fields: {raw_cols}")

    customer_id = purchase_data.get(cols["customer_id"])
    customer_id = int(customer_id) if customer_id is not None else None
    purchase_date = pd.to_datetime(purchase_data.get(cols["date"], pd.Timestamp.today().strftime("%Y-%m-%d")))
    if pd.isna(purchase_date):
        raise ValueError("Invalid purchase date.")

    # Só contam as compras anteriores à data da compra nova
    hist = hist_all.iloc[0:0]
    if customer_id is not None:
        hist = hist_all[(hist_all[cols["customer_id"]] == customer_id) & (hist_all["_dt"] < purchase_date)]

    row = dict.fromkeys(raw_cols, np.nan)  # o que não for indicado fica NaN (o imputer trata)
    if len(hist) > 0:
        status = f"returning_customer ({len(hist)} prior purchases in file)"
        row.update(_returning_customer_features(hist, purchase_date, amount_col))
        last = hist.iloc[-1]
        # Por defeito, usa as categorias da última compra do cliente
        for c in config["preprocessing"]["categorical_features"]:
            if c in last.index:
                row[c] = last[c]
    else:
        status = "new_customer"
        row.update(_new_customer_features())

    row.update(purchase_data)  # o que o utilizador indicar tem prioridade
    row[cols["row_id"]] = purchase_data.get(cols["row_id"], -1)
    row[cols["customer_id"]] = customer_id if customer_id is not None else -1
    row[cols["date"]] = purchase_date.strftime("%Y-%m-%d")

    df = pd.DataFrame([row])
    # Uma coluna toda NaN fica float e o imputer de texto rebenta; forçar object resolve
    for c in config["preprocessing"]["categorical_features"]:
        if c in df:
            df[c] = df[c].astype(object)
    return df, status


def predict_single_purchase(purchase_data: dict, config_path=None, variant=None) -> dict:
    # Probabilidade de retorno, decisão e gasto esperado para uma compra nova
    config = load_config(config_path)
    variant = variant or config["artifacts"]["predict_variant"]
    classifier, regressor, metadata = load_artifacts(config, variant)
    threshold = float(metadata["classification_threshold"])

    row_df, status = build_single_purchase_row(purchase_data, config)
    pred = predict_dataframe(row_df, classifier, regressor, config, threshold,
                             metadata.get("expected_model_input_columns")).iloc[0]

    amount = row_df[config["columns"]["amount"]].iloc[0]
    return {
        "customer_id": purchase_data.get(config["columns"]["extras"]["customer_id"]),
        "customer_status": status,
        "purchase_date": row_df[config["columns"]["extras"]["date"]].iloc[0],
        "current_total_eur": None if pd.isna(amount) else float(amount),
        "return_probability": round(float(pred["return_probability"]), 4),
        "threshold_used": round(threshold, 4),
        "will_return_90d": bool(pred["repeat_purchase_90d"]),
        "repeat_purchase_90d": int(pred["repeat_purchase_90d"]),
        "expected_spend_next_90d_eur": round(float(pred["spend_next_90d"]), 2),
        "spend_if_returns_eur": round(float(pred["spend_if_returns"]), 2),
    }