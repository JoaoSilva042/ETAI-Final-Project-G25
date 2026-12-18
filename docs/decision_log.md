# Decision log

Document *why* decisions were made, not only the final settings.

## D-001 — Do not commit raw CSVs (2026-11-02)
**Status:** Adopted for initial repository.  
**Reason:** Prevent accidental public distribution of assignment data. Keep the project reproducible via a documented import command; Git only tracks code and documentation.

## D-002 — Temporal validation (2026-11-02)
**Status:** Proposal, NOT finalized.  
**Proposal:** Expanding-window folds with 90-day label-availability gap, plus a final untouched time-based holdout.  
**Reason:** The test set is later in time, repeated customers occur, and outcomes require up to 90 days to mature.  
**Next checks:** Count valid labels and customers per proposed fold; confirm available historical metadata at each prediction time; compare sliding windows as sensitivity analysis. Final fold boundaries remain subject to EDA.

## D-003 — Baseline selection
**Status:** Pending.  
**Next:** Establish simple classification and conditional-spend baselines before optimizing models.

---

# Session 2026-12-16/17 — integration, reproducibility and EDA → config

## D-004 — Reproducibility: seed in every random component (2026-12-16)
**Status:** Adopted.  
**Evidence:** Two runs with the same config gave different fold AUCs (0.773 vs 0.777), different tuned `C` and a threshold of 0.28 vs 0.45.  
**Cause:** `TargetEncoder` and the tree/boosting models had no `random_state`.  
**Decision:** pass `seed` to `TargetEncoder` and to the models that use randomness (`random_forest`, `oblique_random_forest`, `adaboost`, `xgboost`) via a `_HAS_SEED` set in `build_model`. Ridge, logistic regression (default solver) and dummies are deterministic. Verified: two consecutive runs now produce identical scoreboard rows. All earlier scoreboard rows were discarded.

## D-005 — `main.py --config` (2026-12-16)
**Status:** Adopted.  
**Decision:** `main.py` takes `--config` (default `None` → `config.yaml` at the project root, resolved from the root, not from the current directory) and passes it to `evaluate_holdout`.

## D-006 — Client interface takes a purchase in the `test.csv` format (2026-12-16)
**Status:** Adopted.  
**Decision:** `client.py --input <csv|json>` or `--id <test.csv ID>`. The purchase arrives with the same columns as the supplied data; the client does not rebuild historical features from raw history. New vs returning customer is read from `prior_purchase_count` (0 or missing → new). The column name lives in `columns.prior_purchase_count`.  
**Reason:** the data already represents new customers (prior count 0, history features 0/NaN); rebuilding features needed ~100 lines of approximations and hard-coded column names.

## D-007 — Explainability runs only in `--final`, on the `full` model (2026-12-17)
**Status:** Adopted (implementation assigned to Beatriz).  
**Decision:** SHAP and LIME explain the `full` model (the one used in production). Permutation importance needs held-out data, so it refits copies on the outer folds; `train_task` returns `outer_splits` for that. Revisit splitting `train_task` responsibilities if time allows.

## D-008 — Experiment protocol (2026-12-17)
**Status:** Adopted.  
**Decision:** phase 1 compares models with tuning on, a fixed base preprocessing, and feature selection and anomaly scoring off; one run per model unless a tuned hyperparameter sits on the edge of its search range. If the top two of a task differ by less than the fold-to-fold variation, both go to phase 2. Later phases: preprocessing → switches (anomaly, feature selection, log target) → EDA questions. Same commit, same `n_trials`, one scoreboard file per person.

## D-009 — Cross-variable rules: checked on the data (2026-12-17)
**Status:** Adopted.  
**Evidence (train / test violations):**
- rolling windows 30d ≤ 90d ≤ 180d ≤ 365d: only `spend_180d > spend_365d` (15 / 2), all caused by negative `spend_365d`;
- `prior_min ≤ prior_mean`: 16 / 2, all caused by negative `prior_mean_purchase_value`;
- `prior_mean ≤ prior_max`: **61 / 8**, none with negative values; the mean is 1.4× to 2.6M× the max → corrupted values;
- `prior_purchase_count = 0 → days_since_previous_purchase` missing: 0 / 0;
- `Total a Pagar ≈ Total Liquido + Total Imp_`: 0 / 0;
- integer counts: 0 / 0.  
**Superseded by D-010/D-011** (the data check found more errors and the team chose to apply every cross-variable rule).

## D-010 — Hidden numeric placeholder `1e9` and impossible values (2026-12-17)
**Status:** Adopted.  
**Evidence:** exact value `1000000000` in `prior_mean_purchase_value` (train 16 / test 2) and `spend_365d` (15 / 2), a "value unknown" code stored as a number. No text placeholders in numeric columns, no invalid dates. Negative values in `days_since_previous_purchase`, `prior_mean_purchase_value`, `prior_mean_gap_days` (16 each) and `spend_365d` (15). After removing `1e9`, two more corrupted groups: `prior_mean > prior_max` (45 rows; on normal rows the mean equals `prior_total_spend / prior_purchase_count` in 96% of cases, on these 0%) and `prior_max > prior_total_spend` (45 different rows; the max is inflated).  
**Decision:** numeric placeholders become NaN (new config key); every impossible value becomes NaN, through domain rules and cross-variable rules.

## D-011 — Cross-variable rules applied (2026-12-17)
**Status:** Adopted.  
**Decision:** apply all of them even where there are no violations today (cheap, and they protect new data at prediction time): rolling windows 30d ≤ 90d ≤ 180d ≤ 365d (counts and spend), `prior_min ≤ prior_mean ≤ prior_max`, `prior_max ≤ prior_total_spend`. The value of `column` becomes NaN (the column the evidence points to), with a 0.01 tolerance for rounding. `prior_purchase_count = 0 → days missing` left out: it is a conditional rule, not a comparison, and has 0 violations.
**Implementation:** `numeric_placeholders`, `validity_rules` (with `integer`) and `cross_rules` in `config.cleaning`, applied in that order. Check after cleaning: 0 rows with mean > max or max > total; 65 rows removed as before; test keeps 986 rows.

## D-012 — Integer rule (2026-12-17)
**Status:** Adopted.  
**Decision:** `integer: true` for the columns whose observed values are all whole numbers: `N_ Detalhes`, `invoice_count_current_purchase`, `days_since_previous_purchase`, `customer_tenure_days`, `prior_purchase_count`, `purchase_count_30d/90d/180d/365d`. Non-integer values become NaN. No violations today; kept as protection for new data.

## D-013 — Recompute the prior mean in feature engineering (2026-12-17)
**Status:** Adopted.  
**Decision:** where `prior_mean_purchase_value` is missing (after cleaning) and `prior_total_spend` and `prior_purchase_count > 0` are known, fill it with `prior_total_spend / prior_purchase_count`. Deterministic, uses only the row itself, so no leakage. Runs before the ratios (`price_vs_mean` uses the mean). Missing means in train went from 874 after cleaning to 603 (it also fills means that were missing in the raw data).

## D-014 — No category spelling fixes needed (2026-12-17)
**Status:** Adopted.  
**Evidence:** train + test values checked after lowercasing and collapsing spaces, underscores, hyphens and dots: no variants of the same category; every value follows `<prefix> <number>` with one prefix per column. Placeholders in categoricals are already handled by `placeholder_tokens`.  
**Decision:** `canonical_categories: {}` (removed the leftover `zona` mapping from the weekly pipeline).

## D-015 — Rare and unseen categories handled inside the encoder (2026-12-17)
**Status:** Adopted.  
**Evidence:** rare categories in every categorical (e.g. `commercial_zone` Zone 6/7 with 1 row each, `transport_method` with 80 categories) and categories that only appear in test (`payment_type` 1/5/6, Zones 1/5, Warehouse 2, two transport methods). Same approach as the course pipeline: no manual grouping.  
**Decision:** `min_category_frequency: 0.005` per task (a fraction, so the threshold follows the size of each expanding-window fold). One-hot: categories below it are merged into one "infrequent" column, and unseen categories go there too (`handle_unknown="infrequent_if_exist"`). Ordinal: rare categories share one code, unseen get -1. Target encoding: not affected; unseen categories get the global mean. Learned at fit time inside each fold, so no leakage. Alternatives rejected: manual "Other" in cleaning (frequencies would be computed outside the folds), tuning the threshold with Optuna (search spaces are per model).
**Pending:** sklearn's `smooth="auto"` barely shrinks categories with 1–2 rows (no within-category variance). If target encoding wins phase 2, consider a fixed `smooth` (e.g. 10) as a config parameter.

## D-016 — Redundant monetary columns removed from the model features (2026-12-17)
**Status:** Adopted.  
**Evidence:** exact identities on the cleaned train data (max difference ~2e-12): `Total a Pagar = Total Liquido + Total Imp_` and `Total Bruto = Total Liquido + Total Desc_ Linha + Total Desc_ Global`. `Total Imp_` is 0% or 23% of `Total Liquido`, a rate already captured by `tax_ratio`. `Total Portes` and `shipping_ratio` have Spearman ρ = 0.99.  
**Decision:** remove `Total a Pagar`, `Total Bruto`, `Total Imp_` and `Total Portes` from `numeric_features` (kept `shipping_ratio`: the share of the purchase is more informative than the amount). They stay in the data (not `columns_to_drop`), because the ratios and `columns.amount` use them. Other strong correlations (rolling windows, count vs spend, prior std/mean/max; ρ 0.86–0.97) are not identities and are left to feature selection in phase 3.

## D-017 — Engineered features: which ones enter (2026-12-17)
**Status:** Adopted.  
**Method:** each candidate from the EDA notebook computed on the dev rows only (holdout excluded) and compared with the existing features (Spearman) and with both targets.  
**Added:** `recency_ratio` = `days_since_previous_purchase / prior_mean_gap_days` (recency relative to the customer's own rhythm; > 1 = overdue). Low monotonic correlation with the targets (ρ ≈ −0.05), but it is a threshold effect that Spearman does not capture; no existing feature makes the same distinction (max ρ 0.75). `discount_rate` = `Total Desc_ Linha / Total Bruto`, replacing `Total Desc_ Linha` in the features (ρ 0.90 between them; the share of the price is more informative than the amount, same reasoning as `shipping_ratio`). `Total Bruto` is used as the denominator so it stays a plain ratio (no new code).  
**Rejected:** `purchase_frequency` (≈ 1/`prior_mean_gap_days`, ρ 0.94), `avg_spend_365d` (≈ `prior_mean_purchase_value`, ρ 0.91), `purchase_trend_30_90`, `spend_trend_30_90`, `avg_spend_90d` (46% missing: no purchase in 90 days; weak signal, and `spend_90d` already carries more), `profit_margin` (weak signal, ρ 0.11).

## D-018 — No missing-value indicators; random_noise stays for phase 4 (2026-12-17)
**Status:** Adopted.  
**Evidence (dev rows, after cleaning):** missingness compared with the classification target within groups of `prior_purchase_count` (0 / 1 / 2+). Every history feature is missing for exactly the customers whose history cannot produce it: means/min/max/`price_vs_mean` when count = 0 (578 rows), `prior_std_purchase_value` and `prior_mean_gap_days` also when count = 1 (423), `prior_std_gap_days` also when count = 2 (343; all of its "2+" missing rows have count = 2). Within each group, missing vs present shows no difference in the target (χ² p ≥ 0.07). Categoricals (~170 missing each) and `spend_365d` (196): same target rate when missing (p ≥ 0.17).  
**Decision:** missingness is structural and fully explained by `prior_purchase_count`, which is already a feature, so `missing_indicators: {}`. (MNAR cannot be proven or excluded from observed data alone; what was tested is whether missingness carries target information beyond the observed variables, and it does not.) Caveat: a linear model only sees count linearly; if logistic regression wins, indicators for the count = 0/1/2 cases could still help.  
`random_noise` stays in the features; "with vs without" is a phase 4 experiment (also a sanity check for feature selection).

## D-019 — Check of the cleaned data before phase 1 (2026-12-18)
**Status:** Done.  
Train 6534 → 6469 rows (65 removed, as before); test keeps all 986. Dev 5403 / holdout 835 / gap 231; regression rows in dev 2867. Dev and test have the same 45 columns; every feature in the config exists; no infinities; numeric features all numeric. Both pipelines (classification and regression) fit on dev and predict 986 test rows without NaN. Missing values are imputed inside the pipeline (largest: `prior_std_gap_days` 24% in dev). Note: history features are missing much less often in test (e.g. 7% vs 24%) — test customers have longer histories; a distribution shift worth mentioning in the report.

## D-020 — Experiment protocol, per model (2026-12-18)
**Status:** Adopted (refines D-008).  
**Decision:** `tuning.n_trials: 30` for everyone. Each person owns their models through every step:
1. Run with tuning on, feature selection and anomaly scoring off.
2. If a tuned hyperparameter sits at the edge of its search range, widen the range and rerun.
3. Turn on feature selection and run every method (`vote`, `kbest`, `model`, `l1`, `rfe`); keep the best only if it beats step 1/2.
4. Same for anomaly scoring (`isolation_forest`, `lof`), on top of what was kept.
A change is kept only if it improves the mean of the task's main metric by more than the fold-to-fold variation.

## D-021 — One report file per run (2026-12-18)
**Status:** Adopted.  
**Decision:** besides the scoreboard row, each run writes `outputs/runs/run_<run>.txt` (same run id as the scoreboard): the task config, per fold the score, tuned parameters, all metrics and number of features, the mean/std of every metric next to the dummy floor, the final parameters and the final model's features, and the OOF F1 threshold. Run id changed to `YYYY-MM-DD_HH-MM-SS` (no `:`, valid file name on Windows).
