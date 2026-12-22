# ETAI 2026/27 — Group 25: Repeat Purchase and Spend Prediction

This repository contains a modular machine-learning pipeline for a wholesale company.
At the moment of each purchase it answers two questions:

| | Task | Target | Main metric |
|---|---|---|---|
| 1 | Will the customer buy again within the next 90 days? | `repeat_purchase_90d` (0/1) | ROC-AUC (F1 on Kaggle) |
| 2 | If so, how much will they spend in those 90 days? | `spend_next_90d` (€) | RMSE (also MAE and R²) |

The regression model is trained only on customers who returned, so its prediction is
the expected spend *given* a repeat purchase. Both models only use information available
at the time of the purchase.

Every choice that can change without editing code lives in `config.yaml`. From the terminal,
the pipeline:

- **trains** both models from the raw data and saves them, so predicting never retrains;
- **predicts** `test.csv` in batch and writes the Kaggle submission;
- **answers for a single purchase** through a client interface (probability and decision
  of a repeat purchase, and the expected spend), for new and returning customers.

The experiments and the choice of the final models are documented in
[`notebooks/03_Model_Optimisation_and_Selection.ipynb`](notebooks/03_Model_Optimisation_and_Selection.ipynb).

The explanations of both final models (permutation importance, SHAP and LIME) are in
[`notebooks/04_Explainability.ipynb`](notebooks/04_Explainability.ipynb), and the open-ended section, which uses the
predictions to find customers to contact and checks how reliable the spend estimates are, is in
[`notebooks/05_Commercial_Insights.ipynb`](notebooks/05_Commercial_Insights.ipynb).

## Final models

| Task | Model | Cross-validation | Holdout (2024 onwards) |
|---|---|---|---|
| Classification | XGBoost with LOF anomaly score and vote feature selection | ROC-AUC 0.800 | ROC-AUC 0.803, F1 0.788 |
| Regression | Ridge with all features | RMSE 2106 € | RMSE 1863 €, MAE 1129 €, R² 0.591 |

The regressor is trained only on purchases where the customer returned, so it predicts the spend *if the
customer returns*. When the classifier predicts "does not return", the spend is 0 €. The expected value of a
purchase is the probability of returning × the spend if the customer returns.

## Project structure

```text
.
├── main.py                   # runs the pipeline: compares configurations with nested CV; --final evaluates the holdout and saves the final models
├── predict.py                # batch prediction for test.csv (Kaggle submission + regression predictions)
├── client.py                 # client interface: prediction for one purchase
├── config.yaml               # every choice that can change without editing code
├── requirements.txt
├── data/raw/                 # train.csv, test.csv, clientes.csv, sample_submission.csv
├── data/examples/            # single purchases to try the client interface
├── src/
│   ├── data.py               # reads the CSV files
│   ├── cleaning.py           # placeholders, validity rules, cross-column rules, duplicates
│   ├── feature_engineering.py# ratios, date features, missing-value indicators
│   ├── split.py              # dev / holdout split and features vs targets
│   ├── validation.py         # temporal outer folds
│   ├── tuning.py             # inner folds and Optuna search
│   ├── preprocessing.py      # imputers, scalers, encoders, anomaly score
│   ├── feature_selection.py  # selection methods
│   ├── models/factory.py     # builds the full pipeline for each model
│   ├── train.py              # nested CV, final fit, F1 threshold
│   ├── evaluate.py           # holdout evaluation of the dev models
│   ├── explain.py            # SHAP, LIME and permutation importance of the full models
│   ├── predict.py            # batch and single-purchase prediction
│   ├── artifacts.py          # saves and loads models and metadata
│   ├── results.py            # scoreboard and run reports
│   └── utils.py              # paths and config loading
├── artifacts/models/
│   ├── dev/                  # each task's model, trained on the development period (used for the holdout)
│   └── full/                 # each task's model, refitted on all labelled rows (used for predictions; included in the repository)
├── outputs/
│   ├── runs.csv              # scoreboard of the first experiments (earlier data versions)
│   ├── runs_final.csv        # scoreboard on the final data: one row per task per run
│   ├── runs/                 # full report of each run
│   └── figures/              # holdout plots and explanations of the final models
└── notebooks/                # EDA (01), experiment summary (03), explainability (04) and commercial insights (05)
```

## Environment setup

The project uses [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and every
dependency from `uv.lock`. Run every command from the repository root.

### 1. Install uv (once per computer)

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal so that the `uv` command is found.

### 2. Create the environment (once per clone)

Same command on macOS and Windows:

```bash
uv sync --locked
```

### 3. Run

Prefix every command with `uv run` (no need to activate anything), for example:

```bash
uv run python main.py
```

### Without uv

A `requirements.txt` exported from `uv.lock` is also provided. With Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration (`config.yaml`)

Every run reads `config.yaml` (or another file passed with `--config`). No input column or model
setting is written in `src/`; changing the behaviour means changing this file.

| Section | What it controls | Example change |
|---|---|---|
| `project` | Name and global random seed | `seed: 42` |
| `data` | Paths to the CSV files | point `train` to another file |
| `tasks` | Per task (`classification`, `regression`): model, primary metric, tuning on/off, preprocessing, anomaly score and feature selection | `model: {type: ridge}`, `feature_selection: {enabled: true, method: model}` |
| `cleaning` | Placeholder values, validity rules per column, rules between columns, duplicate handling | add `- {column: spend_365d, max: prior_total_spend}` |
| `feature_engineering` | Ratios, date features, missing-value indicators | add a new ratio with `numerator` / `denominator` |
| `preprocessing` | Which columns are numeric, categorical or ordinal | remove a column from `numeric_features` to leave it out of the model |
| `columns` | ID, customer, date and the two target columns | — |
| `validation` | Holdout start, 90-day horizon, outer and inner fold dates | change `holdout_start` |
| `tuning` | Number of Optuna trials, seed and the search space of every model and selector | `n_trials: 30`, widen `model__learning_rate` |
| `artifacts` | Where models are saved; which variant predicts (`full`); the holdout always uses `dev` | — |
| `outputs` | Paths of the scoreboard, run reports, holdout report, submission and figures | — |
| `evaluation` | Metrics reported for each task | remove `accuracy` from the classification list |
| `explain` | Explanations on/off, purchases explained one by one, sample sizes | add a purchase ID to `ids` |

Available options:

| Key | Options |
|---|---|
| `model.type` (classification) | `dummy`, `logistic_regression`, `random_forest`, `oblique_random_forest`, `adaboost`, `xgboost` |
| `model.type` (regression) | `dummy`, `ridge`, `random_forest`, `adaboost`, `xgboost` |
| `numeric_imputer` | `median`, `mean`, `knn`, `iterative`, `iterative_rf` |
| `categorical_imputer` | `constant`, `most_frequent` |
| `scaler` | `standard`, `robust`, `none` |
| `encoder` | `target`, `onehot`, `ordinal` |
| `anomaly.method` | `isolation_forest`, `lof` |
| `feature_selection.method` | `vote`, `kbest`, `model`, `l1`, `rfe` |

## How to run

Run from the repository root. Commands are shown with `uv run`; without uv, activate the
environment and drop the `uv run` prefix. Every command accepts `--config <file>` to use
another configuration file.

### 1. Compare configurations (experiments)

```bash
uv run python main.py
```

One run scores the configuration in `config.yaml` for both tasks with nested temporal CV.
It appends one row per task to `outputs/runs_final.csv`, writes the full report to
`outputs/runs/run_<date>_<time>.txt` and saves the models trained on the development
period in `artifacts/models/dev/`. The holdout is not touched.

### 2. Train the final models

```bash
uv run python main.py --final
```

With the chosen configuration in `config.yaml`, this does everything in step 1 and then:

- evaluates the `dev` models on the holdout (`outputs/holdout_evaluation.json`,
  `outputs/holdout_predictions.csv`, plots in `outputs/figures/`);
- refits both models on all labelled rows and saves them in `artifacts/models/full/`;
- explains both `full` models with SHAP, LIME and permutation importance
  (`outputs/figures/explain_<task>_full/`).

The final `full` models are included in the repository, so steps 3 and 4 also work right after
cloning and reproduce our Kaggle submission. Running this step replaces them: XGBoost's row and
column sampling can differ between operating systems, so a model retrained on another system can
change a few predictions (46 of the 986 test rows between macOS and Linux).

### 3. Batch prediction for `test.csv`

```bash
uv run python predict.py
```

Uses the `full` models, never retrains, and writes the files below. After changing `config.yaml`,
run `main.py --final` again before predicting, so that the models and the data preparation match.

| File | Content |
|---|---|
| `outputs/submission_kaggle.csv` | `ID`, `repeat_purchase_90d` (the Kaggle submission) |
| `outputs/test_regression_predictions.csv` | `ID`, `repeat_purchase_90d`, `spend_next_90d` for the rows predicted to return |
| `outputs/test_predictions_full.csv` | every row, with the probability and the spend estimate |

`--input <file>` predicts another file with the same columns as `test.csv`; its name is added to
the output files, so the submission is not overwritten.

### 4. Client interface (one purchase)

```bash
uv run python client.py --id 10000391        # a new customer (no previous purchases)
uv run python client.py --id 10000006        # a returning customer
uv run python client.py --input data/examples/new_customer.json
uv run python client.py --input data/examples/returning_customer.csv
```

`--input` takes one purchase in a CSV or JSON file with the same columns as `test.csv` (`ID` is
optional). The client prints the probability and decision of a repeat purchase and the expected spend in the
next 90 days (0 € when the decision is "does not return"), the spend if the customer does return
and the expected value (probability × spend if returns). `customer_status` is `new_customer` when `prior_purchase_count` is 0 and `unknown` when it is missing.

## Data cleaning

All cleaning rules live in `config.yaml` (`cleaning`) and are applied to train and test in the
same way. Impossible values become missing and are imputed later inside the model pipeline;
test rows are never dropped, so every test purchase gets a prediction.

| Problem found | Rule | Effect |
|---|---|---|
| Text placeholders (`-`, `_`, `?`, `nan`, blank) | `placeholder_tokens` → missing | — |
| Hidden numeric placeholder `1000000000` in `prior_mean_purchase_value` and `spend_365d` | `numeric_placeholders` → missing | 31 train / 4 test values |
| Negative amounts, days and counts; non-integer counts | `validity_rules` (`min`, `integer`) → missing | e.g. 16 negative `days_since_previous_purchase` |
| Values that contradict other columns (rolling windows not increasing, prior mean outside [min, max], prior max above the total, `spend_365d` above the total prior spend) | `cross_rules` → missing (0.01 tolerance) | e.g. 45 rows with prior mean > prior max; 39 train / 7 test `spend_365d` values |
| Rows with more than 90% of the features missing | dropped (train only) | 65 train rows |
| Duplicated rows and IDs | dropped (train only) | none found |

After cleaning, a missing `prior_mean_purchase_value` is recomputed as
`prior_total_spend / prior_purchase_count` when both are known (603 instead of 874 missing in train).

Feature engineering adds purchase ratios (`shipping_ratio`, `tax_ratio`, `price_vs_mean`,
`recency_ratio`, `discount_rate`) and cyclical month/day-of-week features. `Total a Pagar`,
`Total Bruto`, `Total Imp_` and `Total Portes` stay out of the model: the first two are exact
sums of other columns and the last two are captured by `tax_ratio` and `shipping_ratio`.
Most missing history values are structural: customers with 0, 1 or 2 previous purchases
(about 22% of the training rows) have no previous value, gap or spread to compute. Four 0/1
indicators, created before imputation, mark them: `prior_mean_purchase_value_was_missing`,
`prior_std_purchase_value_was_missing`, `prior_std_gap_days_was_missing` and
`days_since_previous_purchase_was_missing`. The median made these customers look like regular
ones, and linear models cannot recover that from `prior_purchase_count`.

### Why `clientes.csv` is not used

Most of its columns are the customer's name and location, many of them with almost one value per
customer, and `customer_type` is empty. The only two that looked relevant were `commercial_region` and `customer_since_year`. We thought that most of their
information was already covered by the main dataset, through the purchase history and
`customer_tenure_days`, so we did not include them. Testing them further is a possible improvement.

## Model evaluation

### Validation design

Rows are purchases ordered in time, so every split is temporal and a purchase is only used
for training once its 90-day target is fully known.

| Set | Period | Rows (classification) | Role |
|---|---|---|---|
| Development | up to 2023-10-03 | 5,403 | nested CV, tuning and the `dev` models |
| Gap | 2023-10-04 – 2023-12-31 | 231 | left out: their targets overlap the holdout |
| Holdout | from 2024-01-01 | 835 | used in `--final` to check the candidate models for overfitting: their holdout score is compared with their CV score. It was opened for more than one candidate, so it is a check and not a fully independent estimate |
| `test.csv` | after the training data | 986 | Kaggle (no labels) |

**Outer loop (model assessment):** three expanding-window folds. Each one trains on every
purchase up to 90 days before its validation year starts and validates on the next 12 months
(starting 2020-10-01, 2021-10-01 and 2022-10-01).
**Inner loop (tuning):** inside each outer training set, three expanding-window splits with
6-month validation periods and the same 90-day gap. Optuna runs 30 trials (seed 42) to
maximise ROC-AUC (classification) or minimise RMSE (regression).

Everything that learns from data (imputers, scalers, encoders, anomaly detectors, feature
selectors) is part of the model pipeline, so it is refitted inside every fold.

### Metrics and comparison

- Every run reports a **dummy floor** on the same folds (majority class / mean spend), so each
  score can be read against "no model".
- The final parameters are fixed in `config.yaml` (`tune: false`). They were found with the whole
  development period, so the CV scores of `--final` are slightly optimistic; the nested scores are
  those of the tuned runs in the scoreboard.
- Ridge can predict a negative spend. In the holdout evaluation, `predict.py` and `client.py` these
  values become 0 €; in the CV they do not, so the CV error is slightly pessimistic (RMSE of 2101 €,
  against 2093 € with the same correction).
- Configurations were compared **case by case**, looking at the score on each of the 3 outer folds,
  the mean and the training cost.
- The scoreboard (`outputs/runs_final.csv`) has one row per task per run, with the configuration,
  the score on each fold and every metric next to its floor. Two runs are only compared if
  they used the same data and cleaning.

## Pipeline components

Each component is switched on or off per task in `config.yaml` (`tasks.<task>`), so two runs
that differ in one setting measure what that setting adds.

### Models

| `model.type` | Classification | Regression | Tuned hyperparameters |
|---|:---:|:---:|---|
| `dummy` | ✓ | ✓ | — (floor) |
| `logistic_regression` / `ridge` | ✓ | ✓ | `C` / `alpha` |
| `random_forest` | ✓ | ✓ | trees, depth, leaf size, features per split |
| `oblique_random_forest` | ✓ | | trees, projections per tree, depth, leaf size |
| `adaboost` | ✓ | ✓ | base-tree depth, rounds, learning rate (and loss for regression) |
| `xgboost` | ✓ | ✓ | trees, learning rate, depth, child weight, row/column sampling, `reg_lambda` |

Search ranges are in `tuning.search_spaces`. A range was widened when the tuned value sat at its
edge, except for XGBoost: a learning rate down to 0.001 produced almost constant probabilities,
so its ranges went back to the original ones.

### Feature selection

`feature_selection.method`: `kbest` (mutual information), `model` (random-forest importance),
`l1` (L1-penalised linear model), `rfe` (recursive elimination with a linear model) or `vote`
(random forest, gradient boosting and L1 vote; a feature stays with at least `min_votes`).
The selector's own parameter (`k`, threshold, `min_votes`...) is tuned together with the model.

### Missing values

`numeric_imputer`: `median`, `mean`, `knn`, `iterative` or `iterative_rf`.
`categorical_imputer`: `constant` (missing becomes its own category) or `most_frequent`.
Rare categories (below `min_category_frequency`) and categories unseen in training are
handled inside the encoder, so new data never breaks prediction.

### Anomaly score

`anomaly.method`: `isolation_forest` or `lof`. Purchases are never removed; the detector adds
one `anomaly_score` column, fitted on the training rows of each fold.
