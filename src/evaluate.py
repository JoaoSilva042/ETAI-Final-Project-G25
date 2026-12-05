# Avaliação dos modelos guardados (variante dev) no holdout temporal.
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, mean_absolute_error, precision_score, r2_score, recall_score,
                             roc_auc_score, root_mean_squared_error)

from src.artifacts import load_artifacts
from src.cleaning import clean_dataset
from src.data import load_data
from src.feature_engineering import feature_engineering
from src.split import split_XY, split_dev_holdout
from src.utils import load_config, resolve_path


def _by_quarter(dates, y_true, y_prob, y_pred) -> dict:
    # Métricas por trimestre do holdout: o modelo mantém-se estável no tempo?
    d = pd.DataFrame({"q": pd.to_datetime(dates).dt.to_period("Q").astype(str).to_numpy(),
                      "y": y_true, "p": y_prob, "pred": y_pred})
    out = {}
    for q, g in d.groupby("q"):
        out[q] = {
            "n": int(len(g)),
            "positive_rate": float(g["y"].mean()),
            # O AUC só existe se o trimestre tiver as duas classes
            "roc_auc": float(roc_auc_score(g["y"], g["p"])) if g["y"].nunique() == 2 else None,
            "f1": float(f1_score(g["y"], g["pred"], zero_division=0)),
        }
    return out


def _error_by_decile(y_true, y_pred) -> dict:
    # Erro por decil do gasto real: com o gasto muito assimétrico, o R² global esconde onde o modelo falha
    d = pd.DataFrame({"y": y_true, "p": y_pred})
    d["decile"] = pd.qcut(d["y"], 10, labels=False, duplicates="drop")
    return {
        int(k): {"mean_actual": float(g["y"].mean()), "mean_predicted": float(g["p"].mean()),
                 "mae": float(mean_absolute_error(g["y"], g["p"]))}
        for k, g in d.groupby("decile")
    }


def _save_figures(fig_dir, y_true_cls, y_prob, y_true_ret, y_pred_ret) -> None:
    import matplotlib
    matplotlib.use("Agg")  # sem janela: funciona também em servidores e no terminal
    import matplotlib.pyplot as plt
    from sklearn.calibration import CalibrationDisplay
    from sklearn.metrics import RocCurveDisplay

    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true_cls, y_prob, ax=ax)
    ax.set_title("ROC curve on the holdout")
    fig.savefig(fig_dir / "roc_holdout.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()
    CalibrationDisplay.from_predictions(y_true_cls, y_prob, n_bins=10, ax=ax)
    ax.set_title("Calibration on the holdout")
    fig.savefig(fig_dir / "calibration_holdout.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.scatter(y_true_ret, y_pred_ret, s=8, alpha=0.5)
    lim = [1, max(float(np.max(y_true_ret)), float(np.max(y_pred_ret)))]
    ax.plot(lim, lim, "k--", linewidth=1)  # diagonal = previsão perfeita
    ax.set_xscale("log")
    ax.set_yscale("log")  # escala log por causa da assimetria do gasto
    ax.set_xlabel("Actual spend (EUR)")
    ax.set_ylabel("Predicted spend (EUR)")
    ax.set_title("Regression: predicted vs actual (customers who returned)")
    fig.savefig(fig_dir / "regression_pred_vs_actual.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.hist(np.asarray(y_pred_ret) - np.asarray(y_true_ret), bins=40)
    ax.set_xlabel("Residual (predicted - actual, EUR)")
    ax.set_title("Regression residuals")
    fig.savefig(fig_dir / "regression_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_holdout(config_path=None, variant=None) -> dict:
    # Avalia no holdout e grava o relatório JSON, as previsões em CSV e as figuras
    config = load_config(config_path)
    # Tem de ser o modelo treinado SÓ no dev, senão o holdout já foi visto no treino
    variant = variant or config["artifacts"]["eval_variant"]
    classifier, regressor, metadata = load_artifacts(config, variant)
    threshold = float(metadata["classification_threshold"])

    # Mesmas regras fixas do treino (sem leakage), depois o mesmo corte dev/holdout
    raw_train = load_data(str(resolve_path(config["data"]["train"])))
    df_clean = clean_dataset(raw_train, config["cleaning"], is_train=True)
    df_eng = feature_engineering(df_clean, config["feature_engineering"])
    _, df_holdout = split_dev_holdout(df_eng, config["validation"])
    X_hold, y_reg_hold, y_class_hold, extras_hold = split_XY(df_holdout, config["columns"])

    expected_cols = metadata.get("expected_model_input_columns")
    if expected_cols:
        missing = [c for c in expected_cols if c not in X_hold.columns]
        if missing:
            raise ValueError(f"Columns missing from the holdout: {missing}")
        X_hold = X_hold[expected_cols]

    # 1. Classificação (todo o holdout)
    y_true = pd.to_numeric(y_class_hold, errors="raise").astype(int).to_numpy()
    y_prob = classifier.predict_proba(X_hold)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    y_pred_05 = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    cls_metrics = {
        "n_samples": int(len(y_true)),
        "positive_rate_actual": float(y_true.mean()),
        "positive_rate_predicted": float(y_pred.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "threshold_oof": threshold,
        "f1_at_oof_threshold": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision_at_oof_threshold": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_at_oof_threshold": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_true, y_pred_05, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    # Referências para interpretar o F1: dizer sempre "volta" já dá um F1 alto
    baselines = {
        "f1_always_predict_return": float(f1_score(y_true, np.ones_like(y_true), zero_division=0)),
        "roc_auc_random": 0.5,
    }
    by_quarter = _by_quarter(extras_hold[config["columns"]["extras"]["date"]], y_true, y_prob, y_pred)

    # 2. Regressão condicional (clientes que realmente voltaram e têm gasto conhecido)
    y_reg = pd.to_numeric(y_reg_hold, errors="coerce")
    returners = (y_true == 1) & y_reg.notna().to_numpy()
    y_true_ret = y_reg.to_numpy()[returners]
    y_pred_ret = np.maximum(0.0, regressor.predict(X_hold.loc[returners]))
    reg_metrics = {
        "n_actual_returners_with_spend": int(returners.sum()),
        "mean_actual_spend": float(np.mean(y_true_ret)),
        "mean_predicted_spend": float(np.mean(y_pred_ret)),
        "rmse": float(root_mean_squared_error(y_true_ret, y_pred_ret)),
        "mae": float(mean_absolute_error(y_true_ret, y_pred_ret)),
        "r2": float(r2_score(y_true_ret, y_pred_ret)),
        "error_by_spend_decile": _error_by_decile(y_true_ret, y_pred_ret),
    }

    # 3. End-to-end coerente (opção A): previsto 0 -> 0 €; previsto 1 -> regressor
    all_preds = np.zeros(len(X_hold), dtype=float)
    pos = y_pred == 1
    if pos.any():
        all_preds[pos] = np.maximum(0.0, regressor.predict(X_hold.loc[pos]))
    # Ficam de fora os que voltaram mas não têm gasto conhecido
    known = (y_true == 0) | y_reg.notna().to_numpy()
    y_comb = np.where(y_true == 0, 0.0, y_reg.fillna(0.0).to_numpy())[known]
    combined = {
        "n_evaluated_rows": int(known.sum()),
        "rmse": float(root_mean_squared_error(y_comb, all_preds[known])),
        "mae": float(mean_absolute_error(y_comb, all_preds[known])),
        "r2": float(r2_score(y_comb, all_preds[known])),
    }

    report = {
        "model_variant": variant,
        "holdout_start": config["validation"]["holdout_start"],
        "baselines": baselines,
        "classification": cls_metrics,
        "classification_by_quarter": by_quarter,
        "regression_conditional_on_return": reg_metrics,
        "combined_coherent_pipeline": combined,
    }
    report_path = resolve_path(config["outputs"]["holdout_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Detalhe por linha do holdout
    ex = config["columns"]["extras"]
    preds_df = pd.DataFrame({
        "ID": extras_hold[ex["row_id"]].values,
        "customer_id": extras_hold[ex["customer_id"]].values,
        "purchase_date": extras_hold[ex["date"]].values,
        "actual_repeat_90d": y_true,
        "predicted_probability": y_prob,
        "predicted_repeat_90d": y_pred,
        "actual_spend_next_90d": y_reg.values,
        "predicted_spend_next_90d": all_preds,
    })
    preds_path = resolve_path(config["outputs"]["holdout_predictions"])
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(preds_path, index=False)

    _save_figures(resolve_path(config["outputs"]["figures_dir"]), y_true, y_prob, y_true_ret, y_pred_ret)
    return report