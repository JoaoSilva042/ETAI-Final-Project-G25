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

All modelling decisions and their evidence are recorded in
[`docs/decision_log.md`](docs/decision_log.md); every experiment is summarised in
[`notebooks/03_Model_Optimisation_and_Selection.ipynb`](notebooks/03_Model_Optimisation_and_Selection.ipynb).

## Project structure

```text
.
├── main.py                   # runs the pipeline: compares configurations with nested CV; --final evaluates the holdout and saves the final models
├── predict.py                # batch prediction for test.csv (Kaggle submission + regression predictions)
├── client.py                 # client interface: prediction for one purchase
├── config.yaml               # every choice that can change without editing code
├── requirements.txt
├── data/raw/                 # train.csv, test.csv, clientes.csv, sample_submission.csv
├── src/
│   ├── data.py               # reads the CSV files
│   ├── cleaning.py           # placeholders, validity rules, cross-column rules, duplicates
│   ├── feature_engineering.py# ratios, date features
│   ├── split.py              # dev / holdout split and features vs targets
│   ├── validation.py         # temporal outer folds
│   ├── tuning.py             # inner folds and Optuna search
│   ├── preprocessing.py      # imputers, scalers, encoders, anomaly score
│   ├── feature_selection.py  # selection methods
│   ├── models/factory.py     # builds the full pipeline for each model
│   ├── train.py              # nested CV, final fit, F1 threshold
│   ├── evaluate.py           # one-time holdout evaluation
│   ├── predict.py            # batch and single-purchase prediction
│   ├── artifacts.py          # saves and loads models and metadata
│   ├── results.py            # scoreboard and run reports
│   └── utils.py              # paths and config loading
├── artifacts/models/
│   ├── dev/                  # each task's model, trained on the development period (used for the holdout)
│   └── full/                 # each task's model, refitted on all labelled rows (used for predictions)
├── outputs/
│   ├── runs.csv              # scoreboard: one row per task per run
│   ├── runs/                 # full report of each run
│   └── figures/              # holdout plots
├── notebooks/                # EDA (01, 02) and experiment summary (03)
└── docs/decision_log.md      # every decision and its evidence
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

Every run reads `config.yaml` (or another file passed with `--config`). Nothing in `src/`
names a column or a model setting; changing the behaviour means changing this file.

| Section | What it controls | Example change |
|---|---|---|
| `project` | Name and global random seed | `seed: 42` |
| `data` | Paths to the four CSV files | point `train` to another file |
| `tasks` | Per task (`classification`, `regression`): model, primary metric, tuning on/off, preprocessing, anomaly score and feature selection | `model: {type: ridge}`, `feature_selection: {enabled: true, method: model}` |
| `cleaning` | Placeholder values, validity rules per column, rules between columns, duplicate handling | add `- {column: spend_365d, max: prior_total_spend}` |
| `feature_engineering` | Ratios, date features, missing-value indicators | add a new ratio with `numerator` / `denominator` |
| `preprocessing` | Which columns are numeric, categorical or ordinal | remove a column from `numeric_features` to leave it out of the model |
| `columns` | ID, customer, date and the two target columns | — |
| `validation` | Holdout start, 90-day horizon, outer and inner fold dates | change `holdout_start` |
| `tuning` | Number of Optuna trials, seed and the search space of every model and selector | `n_trials: 30`, widen `model__learning_rate` |
| `artifacts` | Where models are saved; which variant evaluates (`dev`) and which predicts (`full`) | — |
| `outputs` | Paths of the scoreboard, run reports, holdout report, submission and figures | — |
| `evaluation` | Metrics reported for each task | remove `accuracy` from the classification list |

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
It appends one row per task to `outputs/runs.csv`, writes the full report to
`outputs/runs/run_<date>_<time>.txt` and saves the models trained on the development
period in `artifacts/models/dev/`. The holdout is not touched.

### 2. Train the final models

```bash
uv run python main.py --final
```

With the chosen configuration in `config.yaml`, this does everything in step 1 and then:

- evaluates the `dev` models **once** on the holdout (`outputs/holdout_evaluation.json`,
  `outputs/holdout_predictions.csv`, plots in `outputs/figures/`);
- refits both models on all labelled rows and saves them in `artifacts/models/full/`.

This step must run before steps 3 and 4.

### 3. Batch prediction for `test.csv`

```bash
uv run python predict.py
```

Uses the `full` models, never retrains, and writes:

| File | Content |
|---|---|
| `outputs/submission_kaggle.csv` | `ID`, `repeat_purchase_90d` (the Kaggle submission) |
| `outputs/test_regression_predictions.csv` | `ID`, `repeat_purchase_90d`, `spend_next_90d` for the rows predicted to return |
| `outputs/test_predictions_full.csv` | every row, with the probability and the spend estimate |

`--input <file>` predicts another file with the same columns as `test.csv`.

### 4. Client interface (one purchase)

```bash
uv run python client.py --id 10000391        # a new customer (no previous purchases)
uv run python client.py --id 10000006        # a returning customer
uv run python client.py --input purchase.csv # one purchase in a CSV or JSON file, same columns as test.csv
```

It prints the probability and decision of a repeat purchase and the expected spend in the
next 90 days. A customer is treated as new when `prior_purchase_count` is 0 or missing.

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
ones, and linear models cannot recover that from `prior_purchase_count` (D-035).

## Model evaluation

### Validation design

Rows are purchases ordered in time, so every split is temporal and a purchase is only used
for training once its 90-day target is fully known.

| Set | Period | Rows (classification) | Role |
|---|---|---|---|
| Development | up to 2023-10-03 | 5,403 | nested CV, tuning and the `dev` models |
| Gap | 2023-10-04 – 2023-12-31 | 231 | left out: their targets overlap the holdout |
| Holdout | from 2024-01-01 | 835 | opened in `--final` to check the candidate models for overfitting: their holdout score is compared with their CV score |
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
- The F1 threshold is chosen on the out-of-fold predictions of the outer loop, never on the
  holdout or the test set.
- A configuration replaces the current one only if it is better on **at least 2 of the 3
  outer folds and on the mean**; when several pass, the best mean wins, and a near-tie that
  makes the pipeline slower is not kept.
- The scoreboard (`outputs/runs.csv`) has one row per task per run, with the configuration,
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

Search ranges are in `tuning.search_spaces`. A range was widened whenever the tuned value
sat at its edge (e.g. XGBoost's learning rate down to 0.001).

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
