# Decision log

Document *why* decisions were made, not only the final settings.

## D-001 — Do not commit raw CSVs (2026-11-02)
**Status:** Adopted for initial repository.  
**Reason:** Prevent accidental public distribution of assignment data. Keep the project reproducible via a documented import command; Git only tracks code and documentation.  
**Superseded (2026-12-19):** the four CSV files are tracked in `data/raw/`, so that whoever clones the repository can run every command without a separate download or import step. The import script (`src/prepare_data.py`) was removed.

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

## D-022 — Phase 1 results for logistic/ridge and xgboost (2026-12-18)
**Status:** Done.  
Means over the 3 outer folds (feature selection and anomaly scoring off).

| Run | Classification (ROC AUC) | Regression (RMSE) |
|---|---|---|
| Baseline: logistic / ridge, `tune: false` (sklearn defaults `C=1`, `alpha=1`) | 0.7999 | -2179 |
| Logistic / ridge, tuned | 0.7990 | -2182 |
| Xgboost, tuned (wider ranges, see below) | 0.7974 | -2292 |

Tuning the linear models does not improve on the defaults: the chosen `C` ranges from 0.03 to 3.5 across folds and `alpha` from 56 to 482 with almost no change in score, so the score surface is flat in the regularization strength. No leakage found: no target or ID column among the features, feature engineering is row-wise, all preprocessing is fitted inside the pipeline per fold, and the 90-day gap between outer train and validation matches the target horizon. The best single feature (`purchase_count_365d`) has AUC 0.75 on its own; the signal is concentrated in a few monotonic history features, which a linear model already captures.  
**Xgboost search ranges widened** (both tasks): `learning_rate` low 0.01 → 0.001, `reg_lambda` high 10 → 100, `n_estimators` high 600 → 2000. With the old ranges `learning_rate` sat at the lower edge (0.011, three times) and `reg_lambda` near the upper edge (7.9–8.6). After widening, nothing sits at an edge. Classification AUC moved 0.795 → 0.797 (no real change).  
Runs are reproducible: repeating a run with the same seed gives identical scores and parameters.

## D-023 — Regression target not log-transformed (2026-12-18)
**Status:** Adopted.  
**Decision:** `log_target: false`. The business question is to get the big spenders right, and RMSE in euros is the metric that weights those errors most. Training on log(spend) would optimize relative errors and treat a 50% miss on a 100 € customer the same as on a 10 000 € customer. A run with `log_target: true` is optional, only if time allows.

## D-024 — Feature selection results (2026-12-18)
**Status:** Adopted.  
**Criterion:** a selector replaces the current choice only if it wins on at least 2 of the 3 outer folds and on the mean.  
**Logistic / ridge:** no selector beats "no selection". Classification AUC: none 0.7990, `l1` 0.7973, `rfe` 0.7960, `vote` 0.7927, `model` 0.7919. Regression RMSE: none -2182, `rfe` -2171, `vote` -2190, `model` -2198, `l1` -2218. `rfe` wins on the mean but only on fold 3 (loses folds 1 and 2): treated as noise. **Decision: selection off for both linear models.**  
**Xgboost, classification:** `model` 0.7935 vs none 0.7974. **Decision: selection off.**  
**Xgboost, regression:** `model` -2092 (folds -1829 / -2025 / -2421) vs none -2292 (-1904 / -2162 / -2809): better on all 3 folds, and better than ridge on 2 of 3. `vote` (after the fix below) -2240 and `kbest` -2338 lose on all 3 folds against `model`. `rfe` and `l1` were not run on xgboost: both judge features with a linear model (Ridge / Lasso), which does not match a tree model, and each extra method tried on the same 3 folds increases the chance of picking a winner by luck. **Decision: `model` for xgboost regression.** The final model keeps 5 features (`prior_total_spend`, `purchase_count_180d`, `spend_180d`, `spend_365d`, `month_sin`); `random_noise` is dropped in both tasks. With few regression rows (1600–2400 per fold), removing weak features limits overfitting; `kbest` also kept few features (13–20) and still lost, so it is which features, not only how many: `model` ranks them with a random forest, which sees features jointly, while `kbest` scores each one alone.  
**Bug fixed in `VoteSelector`:** its L1 judge used `l1_strength = 0.01` for both tasks. That is a strong `C` for classification but a near-zero `alpha` for the Lasso in regression, so no coefficient reached zero, every feature got the L1 vote and, with `min_votes: 1`, nothing was removed (40 of 40 features). `build_selector` now passes a task-specific default (0.01 for classification, 10.0 for regression), the same rule the `l1` method already used. After the fix the vote keeps 35–37 features.

## D-025 — Anomaly scoring results (2026-12-18)
**Status:** Adopted.  
`AnomalyScore` appends one column (`anomaly_score`); no rows are removed.  
**Xgboost:** classification (no selection) isolation forest 0.7988, LOF 0.7982, off 0.7974 — gains far below the fold-to-fold std (0.0065). Regression (`model` selection) isolation forest -2356 and LOF -2167, both worse than off (-2092); with isolation forest fold 3 jumps to -3158 (R² -0.02). Likely cause: the detector is fitted on the past, the fold-3 validation period (Oct 2022 – Sep 2023) looks "unusual" to it, and the trees split on a column whose meaning has shifted.  
**Logistic / ridge:** isolation forest gives the same scores as off to the 3rd–4th decimal (the regularized model gives the column a near-zero coefficient); LOF is slightly worse (0.7963, -2185).  
**Decision: anomaly scoring off for all models.** Simpler pipeline, no consistent gain.  
**Open point:** fold 3 is the worst fold for every regression model. RMSE worsens much more than MAE there (31% vs 13% against fold 1 for xgboost + `model`), which points to a few very large errors; hypothesis (not yet checked): a few customers in that period spent far above anything seen in training.

## D-026 — Acceptance rule for experiments (2026-12-18)
**Status:** Adopted (replaces the last line of D-020).  
**Decision:** a change is kept if it beats the current choice on at least 2 of the 3 outer folds **and** on the mean (updated 2026-12-20: winning two folds by a hair while losing the mean is not an improvement). If several options pass, the one with the best mean wins. The gain must also justify the extra cost: a near-tie that makes the pipeline heavier or slower is not kept. Comparing fold by fold is preferred over "mean gain larger than the fold-to-fold std": the std mostly measures how much harder one period is than another, which cancels out when two configurations are compared on the same fold.

## D-027 — Preprocessing results for xgboost (2026-12-18)
**Status:** Adopted.  
One change at a time against the D-024/D-025 configuration (classification: no selection; regression: `model` selection; anomalies off). Scaler not tested: trees only use the order of values. `mean` imputer, `iterative_rf` and the categorical imputer not tested (near-duplicate of median / too slow / D-018 shows missing categoricals carry no target signal).

| Change | Classification AUC (folds; mean) | Regression RMSE (folds; mean) |
|---|---|---|
| current (`median`, `target`) | 0.7935 / 0.8048 / 0.7938; 0.7974 | -1829 / -2025 / -2421; -2092 |
| `encoder: ordinal` | 0.7850 / 0.7807 / 0.7951; 0.7869 | -1968 / -2181 / -2458; -2202 |
| `encoder: onehot` (88 columns) | 0.7941 / 0.8094 / 0.7886; 0.7974 | -1926 / -2130 / -2446; -2167 |
| `numeric_imputer: knn` | 0.7926 / 0.8059 / 0.7939; 0.7975 | -1980 / -2196 / -2478; -2218 |
| `numeric_imputer: iterative` | 0.7963 / 0.8056 / 0.7989; 0.8002 | -1929 / -2231 / -2580; -2247 |

**Decision:** `target` encoder in both tasks (one-hot only ties on the mean with twice the columns). Classification: `iterative` imputer (wins all 3 folds, best mean among the options that pass). Regression: `median` (wins all 3 folds against every alternative; with only 5 features and few rows, imputing "plausible" values for structurally missing history adds noise).  
**Check:** the `IterativeImputer` prints "invalid value encountered in dot" (from its internal `BayesianRidge`) in some inner folds. Fitted on the whole dev set it leaves 0 NaN and 0 inf and converges in 3 iterations, so the warning does not leave missing values for xgboost to handle on its own.

## D-028 — Data issues found while checking the imputer (2026-12-18)
**Status:** Open (for the EDA owner).  
1. **`spend_365d` larger than `prior_total_spend` in 39 train rows (9 in test).** Spending in the last 365 days cannot exceed total prior spending. These values are also oddly precise (e.g. 117091.998718) and reach 522 933 €, while `prior_total_spend` maxes at 205 864 €. Proposed cross rule: `spend_365d <= prior_total_spend` (same for the 30/90/180-day windows and the counts against `prior_purchase_count`). Because the same problem exists in test, the broken value should be set to missing and imputed, not the row dropped.  
2. **Fold 3 of the regression (validation Oct 2022 – Sep 2023):** among returning customers, mean `spend_next_90d` is 2263 € vs 2096 € and 2106 € in folds 1–2, p99 is similar (13 702 vs 11 186 / 14 209), but the maximum is 24 998 € vs 15 595 / 16 248. One or a few customers above anything seen in training explain the larger RMSE without a matching MAE increase.

## D-029 — The spend_365d cleaning rule stays (2026-12-18)
**Status:** Adopted (closes point 1 of D-028).  
The cross rule `spend_365d <= prior_total_spend` sets the 39 impossible train values (7 in test) to missing; they are then imputed. Effect, same configurations before → after the rule:

| Model | Fold 1 | Fold 2 | Fold 3 | Mean |
|---|---|---|---|---|
| Logistic (AUC) | 0.7888 → 0.7889 | 0.8111 → 0.8120 | 0.7972 → 0.7972 | 0.7990 → 0.7993 |
| Ridge (RMSE) | -1923 → -1903 | -2269 → -2105 | -2353 → -2307 | -2182 → -2105 |
| Xgboost, `iterative` (AUC) | 0.7963 → 0.7944 | 0.8056 → 0.8040 | 0.7989 → 0.7932 | 0.8002 → 0.7972 |
| Xgboost, `model` + `median` (RMSE) | -1829 → -1832 | -2025 → -2327 | -2421 → -2588 | -2092 → -2249 |

The linear models improve (extreme values pull a linear coefficient; ridge gains on all 3 folds), xgboost gets worse (for trees the broken values were simply "the largest", i.e. the biggest customers, and imputing the median removes that signal). Truncating at `prior_total_spend` instead of setting to missing was considered (it would likely keep both effects) but rejected: the values are impossible, so they are treated as unknown rather than replaced by a guess that still depends on the corrupted number. Consequence: the xgboost settings in D-024/D-027 were chosen on the data before this rule.

## D-030 — How the holdout is used (2026-12-18)
**Status:** Adopted.  
**Decision:** the candidates (per task) are chosen with the nested CV. The holdout is opened in the `--final` run to check that the chosen model does not overfit: its holdout score is compared with its mean CV score. If it drops by more than the fold-to-fold variation seen in the CV (about 0.01 ROC AUC for classification, about 200 € RMSE for regression), we go back and revise the choice. Small differences between candidates on the holdout do not change the choice. If the holdout is used to revise a model, this is stated in the report, and from then on the only fully independent estimate is the Kaggle test set. Multiple Kaggle submissions are used as a check, not to pick a model from the public leaderboard.

## D-031 — clientes.csv analysed, not integrated (2026-12-18)
**Status:** Adopted.  
All train and test customers appear in `clientes.csv` (1143 customers). Column check against the classification target (in-sample, so optimistic; each customer has several rows):

| Column | Filled | Distinct values | Signal |
|---|---|---|---|
| `customer_type` | 0% | 0 | empty |
| `country_or_region` | 100% | 7 | none (AUC of the per-group repeat rate 0.51; almost all rows in one country) |
| `company_name`, `address`, `postal_code`, `street`, `city` | 48–100% | 417–1141 | close to one value per customer: an identifier, not a feature |
| `commercial_region` | 90% | 33 | repeat rate 0.44–0.94 across regions; AUC 0.62 |
| `customer_since_year` | 100% | 12 | AUC 0.59 |

For comparison, `salesperson` (already used) gives 0.60 and `commercial_zone` 0.51. `commercial_region` overlaps little with `commercial_zone` (normalized mutual information 0.17), and `customer_since_year` correlates only weakly with `customer_tenure_days` (Spearman ρ = -0.29), so both carry some information that is not already in the features. Part of the region signal may just be a handful of loyal customers (the 0.94 region has 10 customers), which the history features already capture.  
**Decision:** not integrated, for lack of time before the deadline (it needs a join on `customer_id` for train and test and new runs for every candidate). Noted as the most promising extension in the report.

## D-032 — Preprocessing results for logistic/ridge (2026-12-18)
**Status:** Adopted.  
On the data after D-029, one change at a time against `median` / `constant` / `robust` / `standard` / `target` (no selection, no anomalies).

| Change | Logistic AUC (folds; mean) | Ridge RMSE (folds; mean) |
|---|---|---|
| current | 0.7889 / 0.8120 / 0.7972; 0.7993 | -1903 / -2105 / -2307; -2105 |
| `scaler: standard` | 0.7893 / 0.8124 / 0.7931; 0.7982 | -1891 / -2121 / -2319; -2110 |
| `encoder: onehot` | 0.7583 / 0.7860 / 0.7753; 0.7732 | -1911 / -2163 / -2284; -2119 |
| `numeric_imputer: knn` | 0.7887 / 0.8145 / 0.7962; 0.7998 | -1896 / -2088 / -2305; -2096 |
| `numeric_imputer: iterative` | 0.7900 / 0.8133 / 0.7973; 0.8002 | -1917 / -2115 / -2305; -2109 |

**Decision: keep the current preprocessing for both linear models.** `standard` wins two logistic folds by 0.0004 each but loses the third by 0.004 and the mean (it does make the logistic converge much faster: 23 s instead of 2 min). One-hot loses badly in the logistic: `categorical_scaler: standard` turns a rare-category dummy into values around 14, so the uniform L2 penalty makes large weights on rare categories cheap and the model overfits (Optuna picked `C` at the lower edge, 0.001, in fold 3). `iterative` (logistic) and `knn` (ridge) improve on all 3 folds but by a negligible margin (+0.0009 AUC, 9 €) at a much higher cost (16 min and 5 min instead of 2 min per run), so by the cost clause of D-026 they are not kept. `ordinal` (arbitrary numbers taken as a linear effect) and `scaler: none` (very different feature scales under one penalty) were not run.

## D-033 — Ridge + RFE becomes the regression candidate (2026-12-20)
**Status:** Adopted (revises the ridge part of D-024).  
On the data after D-029, the oblique-forest runs of 2026-12-20 also ran ridge with each feature selector. Ridge + RFE against ridge without selection (2026-12-18 21:25:49), same data:

| | Fold 1 | Fold 2 | Fold 3 | Mean |
|---|---|---|---|---|
| Ridge, no selection | 1903 | 2105 | 2307 | 2105 |
| Ridge + RFE (run 2026-12-20 12:16:15) | 1897 | 2055 | 2298 | 2083 |

RFE wins on all three folds (by €6, €50 and €9). On the data before D-029 it only won fold 3 (D-024); the impossible `spend_365d` values were distorting the recursive elimination, which ranks features by the size of linear coefficients. The final model keeps 7 features: `customer_tenure_days`, `prior_total_spend`, `spend_90d`, `spend_365d`, `shipping_ratio`, `discount_rate`, `month_sin`.  
**Decision:** the regression candidate is ridge + RFE (median / constant / robust / standard / target, no anomaly score). The gain is small but consistent, and the model becomes simpler to explain.

## D-034 — Ridge with log target tested; random forest rechecked on the cleaned data (2026-12-20)
**Status:** Done.  
**Ridge with `log_target: true`** (three runs of 2026-12-20, paired with the oblique forest): best mean RMSE 3205 (folds 2379 / 4509 / 2727), worse than the dummy floor (2880) and far from ridge on euros (2105). Back-transforming with `expm1` turns small errors on the log scale into very large errors in euros (fold 2), and the tuned `alpha` sat at both edges of its range. This confirms D-023: `log_target: false`.  
**Random forest on the data after D-029:** the chosen configurations, first run without the `spend_365d` rule, were rerun with it (run 2026-12-20 12:42:46). Classification (LOF, no selection): 0.7924 / 0.8022 / 0.8002 → 0.7901 / 0.7992 / 0.7961, mean 0.7982 → 0.7951. Regression (no selection, no anomaly score): 1876 / 2117 / 2646 → 1868 / 2105 / 2898, mean 2213 → 2290. As with XGBoost (D-029), the trees lose the "largest customer" signal carried by the impossible values. Iterative imputation for the random forest was not run: its gain on XGBoost (+0.003) would not close the gap to logistic regression (0.004).

## D-035 — Missing-value indicators for customers without history (2026-12-20)
**Status:** Implemented in `config.yaml`; results pending.  
**Problem:** the history columns are missing by construction for customers with 0, 1 or 2 previous purchases (21.8% of the training rows): there is no previous value, gap or spread to compute. Imputing the median made these customers look like regular ones. Trees can isolate them by splitting on `prior_purchase_count`; linear models cannot.  
**Evidence:** after cleaning and feature engineering, the missing values of three columns match these groups row by row, in train and test (0 differences): `prior_mean_purchase_value` ⇔ 0 purchases, `prior_std_purchase_value` ⇔ at most 1, `prior_std_gap_days` ⇔ at most 2. `days_since_previous_purchase` is missing for all new customers plus 209 training rows with history.  
**Change (config only):** `feature_engineering.missing_indicators` lists these four columns and the four `<column>_was_missing` columns are added to `numeric_features`. The indicators are created before imputation, so they reach the client the same way.  
**Not adopted:** filling the structural gaps with an out-of-range value (-1). With an indicator it does not change the linear models, the expected gain for trees is small, and it would need new code close to the deadline.  
**Results:** to add — finalists with `tune: false` and their best parameters, same folds, with and without the indicators.
