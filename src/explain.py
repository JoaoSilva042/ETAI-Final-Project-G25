import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone, is_regressor
from sklearn.inspection import permutation_importance


def input_columns(preprocessing_config: dict) -> list:
    """The original columns the pipeline uses: numeric, categorical and the missingness flags."""
    return (preprocessing_config["numeric_features"] + preprocessing_config["categorical_features"]
            + [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])])


def permutation_importances(pipeline, X, y, splits, scoring: str, columns: list | None = None, n_repeats: int = 5,
                            random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one original column is shuffled, measured on the validation
    rows of each fold by a copy of the pipeline fitted on that fold's training rows (on rows it
    trained on, it would measure what the model memorised). Mean and std over the folds.
    """
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same index and order")
    if columns is None:
        columns = list(X.columns)
    drops = []
    for train_idx, val_idx in splits:
        fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(fitted, X.iloc[val_idx][columns], y.iloc[val_idx], scoring=scoring,
                                        n_repeats=n_repeats, random_state=random_state)
        drops.append(result.importances_mean)
    drops = np.array(drops)
    return (pd.DataFrame({"importance": drops.mean(axis=0), "std": drops.std(axis=0, ddof=1)}, index=columns)
            .sort_values("importance", ascending=False))


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with readable names."""
    names = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]
    data = pipeline[:-1].transform(X)
    if hasattr(data, "toarray"):
        data = data.toarray()
    return pd.DataFrame(np.asarray(data), columns=names, index=X.index)


def shap_explanation(pipeline, X, X_background, n_background: int = 100, random_state=None) -> shap.Explanation:
    """
    SHAP values of the prediction (positive-class probability or conditional spend) for the rows of `X`: per row, the
    base value (the average prediction over the background rows) plus the contributions
    equals the model's prediction. Tree models use TreeExplainer (exact and fast); other
    models use SHAP's model-agnostic explainer (slower).
    """
    Z = model_input(pipeline, X)
    background = model_input(pipeline, X_background.sample(min(n_background, len(X_background)),
                                                            random_state=random_state))
    model = pipeline[-1]
    try:
        explanation = shap.TreeExplainer(model, data=background, model_output="raw" if is_regressor(pipeline) else "probability")(Z)
    except Exception:                                   # a model TreeExplainer doesn't support
        to_frame = lambda z: pd.DataFrame(z, columns=Z.columns)       # back to named columns, as the model was fitted
        explainer = shap.Explainer((lambda z: model.predict(to_frame(z))) if is_regressor(pipeline)
                                   else (lambda z: model.predict_proba(to_frame(z))[:, 1]), background.to_numpy(),
                                   feature_names=list(Z.columns), seed=random_state)
        explanation = explainer(Z.to_numpy())
    if explanation.values.ndim == 3:                    # one set of values per class: keep the positive class
        explanation = explanation[:, :, 1]
    return explanation


def lime_explanations(pipeline, X_background, X_rows, preprocessing_config: dict, num_features: int = 5,
                      random_state=None) -> list:
    """
    One LIME explanation per row of `X_rows`, in the original columns: LIME samples purchases
    around the row (spread taken from `X_background`), asks the whole pipeline for their
    predictions and fits a small weighted linear model. `num_features` is how many features
    that model may use. LIME can't sample gaps, so gaps are filled first (median, or the most
    frequent category).
    """
    columns = input_columns(preprocessing_config)
    categorical = preprocessing_config["categorical_features"]
    categories = {c: list(pd.Categorical(X_background[c].dropna()).categories) for c in categorical}

    def encode(X):                                      # LIME needs numbers: categories become codes
        out = X[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(X_background[c].mode()[0]).map({v: i for i, v in enumerate(categories[c])})
        return out.fillna(X_background[columns].median(numeric_only=True)).to_numpy(dtype=float)

    def predict_proba(rows):                            # codes back to categories, then the whole pipeline
        X = pd.DataFrame(rows, columns=columns)
        for c in categorical:
            X[c] = [categories[c][int(round(code))] for code in X[c]]
        return pipeline.predict(X) if is_regressor(pipeline) else pipeline.predict_proba(X)

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, class_names=["no", "yes"], mode="regression" if is_regressor(pipeline) else "classification",
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical}, random_state=random_state)
    return [explainer.explain_instance(row, predict_proba, num_features=num_features) for row in encode(X_rows)]


def plot_rankings(table: pd.DataFrame, metric: str, path: str) -> None:
    """
    Saves the two global rankings side by side, in the same feature order: permutation importance
    (mean ± std over folds) and mean |SHAP|.
    """
    table = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.4 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"drop in {metric} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel("mean |SHAP| (change in the prediction)")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_purchase(purchase_id, prediction: float, base_value: float, contributions: pd.Series, values: pd.Series,
                lime, path: str, max_features: int = 8, unit="prediction") -> None:
    """
    Saves one purchase's SHAP contributions (red up, blue down) and LIME weights (green up, red down)
    side by side. `values` are the purchase's values, by feature, shown next to the SHAP names.
    """
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {values[name]}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, fmt="%+.3f", padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel("contribution to the prediction")
    left.set_title(f"SHAP: baseline {base_value:.2f} -> prediction {prediction:.2f}")
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt="%+.3f", padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {lime.local_pred[0]:.2f}, fidelity R2 {lime.score:.2f}")
    for ax in (left, right):
        ax.margins(x=0.25)
    fig.suptitle(f"Purchase ID {purchase_id}: {unit} {prediction:.2f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_global(pipeline, X, y, splits, metric: str, config: dict, out_dir: str) -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` (permutation importance,
    SHAP bar and beeswarm plots, and both rankings side by side) and returns a report comparing
    the two rankings.
    """
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    importances = permutation_importances(pipeline, X, y, splits, metric,
                                          input_columns(config["preprocessing"]),
                                          explain_config.get("n_repeats", 5), seed)
    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(pipeline, sample, X, explain_config.get("n_background", 100), seed)
    mean_abs_shap = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)

    ax = importances["importance"][::-1].plot.barh(xerr=importances["std"][::-1], color="#2a78d6", figsize=(7, 4))
    ax.set_xlabel(f"drop in {metric} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    table = importances.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
    table = table.sort_values("importance", ascending=False)
    plot_rankings(table, metric, os.path.join(out_dir, "rankings.png"))
    return ("\nGlobal explanations of the final model\n"
            f"Permutation importance: drop in {metric} on the validation rows of each fold "
            "(original columns).\nmean |SHAP|: average change in the prediction, on "
            f"{len(sample)} development rows (features the model receives; empty = not kept or not a column).\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nPlots: {out_dir} (rankings.png: both rankings side by side)\n")


def explain_rows(pipeline, X, rows: pd.DataFrame, config: dict, out_dir: str) -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, a LIME plot
    and both side by side, saved to `out_dir`, and returns a report with both explanations. `X`
    provides the reference data. Set rows.index to the purchase IDs.
    """
    if rows.empty:
        return ""
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(pipeline, rows, X, explain_config.get("n_background", 100), seed)
    limes = lime_explanations(pipeline, X, rows, config["preprocessing"],
                              explain_config.get("lime_num_features", 5), seed)
    predictions = pipeline.predict(rows) if is_regressor(pipeline) else pipeline.predict_proba(rows)[:, 1]
    unit = "spend (EUR)" if is_regressor(pipeline) else "repeat probability"

    report = f"\nLocal explanations ({unit})\n"
    for i, (purchase_id, lime) in enumerate(zip(rows.index, limes)):
        purchase = explanation[i]                         # shown with the purchase's original values, not the scaled ones
        purchase.data = np.array([rows.iloc[i].get(name, value) for name, value in zip(purchase.feature_names, purchase.data)],
                               dtype=object)
        shap.plots.waterfall(purchase, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{purchase_id}.png"), dpi=150)
        plt.close("all")
        lime.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{purchase_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        plot_purchase(purchase_id, predictions[i], explanation.base_values[i], contributions,
                    pd.Series(purchase.data, index=purchase.feature_names), lime,
                    os.path.join(out_dir, f"purchase_{purchase_id}.png"), unit=unit)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nPurchase ID {purchase_id}: {unit} {predictions[i]:.3f}\n"
                   f"  SHAP (base {explanation.base_values[i]:.3f} + contributions = prediction):\n"
                   + "".join(f"    {name:<30s} {value:+.3f}\n" for name, value in top.items())
                   + f"  LIME (local linear model, fidelity R2 {lime.score:.2f}):\n"
                   + "".join(f"    {rule:<30s} {weight:+.3f}\n" for rule, weight in lime.as_list()))
    return report + f"\nPlots: {out_dir} (purchase_<id>.png: SHAP and LIME side by side)\n"


def explain_task(pipeline, X, y, splits, task, config, extras_dev, out_dir):
    """Call from --final with the loaded full pipeline and exact train_task inputs."""
    options = config.get("explain") or {}
    if not options.get("enabled", False):
        return ""
    if not extras_dev.index.is_unique or not X.index.is_unique:
        raise ValueError("Expected unique development indices")
    if task == "regression" and y.isna().any():
        raise ValueError("Pass the filtered regression training data")
    ids = extras_dev.loc[X.index, config["columns"]["extras"]["row_id"]]
    selected = ids.isin(options.get("ids") or [])
    rows = X.loc[selected].copy()
    rows.index = ids.loc[selected].astype(int).to_numpy()
    directory = os.path.join(out_dir, f"explain_{task}_full")
    report = explain_global(pipeline, X, y, splits, config["tasks"][task]["metric"], config, directory)
    skipped = set(options.get("ids") or []) - set(rows.index)
    if skipped:
        report += f"IDs outside {task} development data: {skipped}\n"
    return report + explain_rows(pipeline, X, rows, config, directory)



def explain_full(config, task_data, results, extras_dev):
    """Explain deployed full models. Only permutation importance refits clones on dev folds."""
    from src.artifacts import load_artifacts
    from src.utils import resolve_path

    classifier, regressor, _ = load_artifacts(config, "full")
    root = resolve_path(config["outputs"]["figures_dir"])
    for task, pipeline in (("classification", classifier), ("regression", regressor)):
        X, y, _ = task_data[task]
        report = explain_task(pipeline, X, y, results[task]["outer_splits"],
                              task, config, extras_dev, root)
        if report:
            print(report)
            (root / f"explain_{task}_full" / "report.txt").write_text(report, encoding="utf-8")
