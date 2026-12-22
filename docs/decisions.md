# Decision log

Project: motor-pure-premium
Last updated: 2026-12-22
Data: OpenML 41214 (freMTPL2freq), OpenML 41215 (freMTPL2sev)

## 1. Data preparation and audit

### 1.1 Aggregate claims before joining to policies
- Question: how to combine freq and sev without duplicating Exposure?
- Decision: aggregate positive ClaimAmount rows per IDpol in SQL
  (`src/02_policy.sql`), then LEFT JOIN to freq.
- Evidence: freq rows = 678,013; sev rows = 26,639; duplicate IDpol in freq = 0;
  policy rows after join = 678,013.
- Reason: avoid exposure duplication (hand example: 500 / 1.5 = 333.33 vs
  500 / 2.0 = 250.00 when exposure is repeated).
- Audit findings: 6 severity IDs not in freq (quarantined); 9,117 policies where
  ClaimNb != count of positive severity rows; 0 non-positive ClaimAmount;
  0 non-positive Exposure; 1,224 policies with Exposure > 1 (kept in base run,
  documented for sensitivity).
- Totals: exposure 358,499.4 vehicle-years; paid_n 26,444; paid loss 59,909,220;
  overall cost per vehicle-year 167.11 (all policies).

### 1.2 Model paid claims (paid_n), keep ClaimNb for audit
- Decision: paid claim = ClaimAmount > 0; model paid_n consistently in frequency
  and severity; keep ClaimNb only for audit.
- Evidence: ClaimNb total 36,102 vs paid_n total 26,444.
- Reason: dossier instruction; document discrepancy before modelling.

### 1.3 Seeded 70/15/15 split by unique policy ID
- Decision: shuffle unique IDpol with seed 42; train 474,609; valid 101,702;
  test 101,702.
- Test: `tests/test_split.py` confirms no IDpol crosses splits.
- Remaining uncertainty: random split cannot establish future stability; test
  observed pure premium (~137.8) is below train baseline (176.5648), so all
  models overpredict in aggregate on test.

## 2. Model v1 (selected)

### 2.1 Design
- Baseline: training loss / training exposure = 176.5648 per vehicle-year for
  every policy.
- Frequency GLM: Poisson log link; paid_n ~ VehAge + BonusMalus + Area +
  offset(log(Exposure)).
- Severity GLM: Gamma log link; I(loss/paid_n) ~ VehAge + BonusMalus + Area;
  weights = paid_n; on policies with paid_n > 0.
- XGBoost challenger: objective reg:tweedie; tweedie_variance_power 1.5;
  eta 0.05; max_depth 3; seed 42; early stopping on validation.
- Validation used for early stopping; model family choice frozen before opening
  test.

### 2.2 Results (obs/pred = sum(loss) / sum(Exposure * prediction); lower deviance better)
Validation:
- baseline: 0.8631, dev 131.3476
- GLM: 0.8682, dev 126.1176
- XGBoost: 0.9762, dev 125.9431
Test:
- baseline: 0.7803, dev 117.1614
- GLM: 0.7935, dev 111.6610
- XGBoost: 0.8852, dev 111.1393

### 2.3 Findings
- Both models beat the constant baseline clearly.
- GLM captures most of the gain over baseline.
- XGBoost adds only marginal deviance gain over GLM (0.17 validation, 0.52 test).
- All test obs/pred < 1 because test observed loss rate is lower than training.
- Sparse extremes and 20+ age band (exposure 804) show unstable calibration:
  decile 1 GLM 392.5 vs observed 219.4 (XGB 177.5); decile 10 XGB 288.0 vs
  observed 194.7 (GLM 145.0); age 20+ observed 45.6, GLM 163.2, XGB 90.9.

### 2.4 Decision
Retain the transparent frequency-severity GLM as the credible pricing baseline.
Do not adopt the challenger without further validation (time-based split,
regularization, larger sample).

### 2.5 Reproducibility note on XGBoost early stopping (v1)
- Verbose early stopping printed best iteration [86]; xgb.attributes(bst_cv)
  $best_iteration returned 65; scoring used iteration_range c(1, 65).
- Model family selection was frozen before opening test; v1 results recorded as
  produced. Verify attribute/iteration indexing in the installed xgboost version
  for future reruns.

## 3. Model v2 (attempted extension; rejected)

### 3.1 Design
- Added VehAgeBand, DrivAgeBand, Region, log1p(Density) to both GLM and XGBoost
  predictors.
- XGBoost grid: max_depth {3,5} x nrounds {100,300}, selected on validation only.

### 3.2 Validation grid (XGBoost)
- depth 3, 100 rounds: obs/pred 1.0913, dev 132.1761
- depth 5, 100 rounds: 1.1814, 137.7111
- depth 3, 300 rounds: 1.1447, 137.1818
- depth 5, 300 rounds: 1.2899, 146.0051
Selected: depth 3, 100 rounds.

### 3.3 Scores
Validation:
- baseline_v2: 0.8631, dev 131.3476
- glm_v2: 0.8714, dev 132.4953
- xgboost_v2: 1.0913, dev 132.1761
Test (opened after freezing selection):
- baseline_v2: 0.7803, dev 117.1614
- glm_v2: 0.7975, dev 108.3285
- xgboost_v2: 0.9897, dev 110.6587

### 3.4 Rejection reason
- On validation both v2 models were worse than the constant baseline (131.35) and
  clearly worse than v1 (125.94 / 126.12).
- Adding Region/DrivAgeBand/VehAgeBand created sparse cells in the Gamma severity
  GLM; XGBoost overfit quickly with more depth/rounds (obs/pred > 1 on validation).
- Although glm_v2 happened to score better on test, test results cannot be used to
  select the model after validation failed. Selecting it would be test-set leakage.
- v2 outputs archived as an honest negative result; v1 remains selected.

## 4. Final recommendation and limitations
- Use the v1 frequency-severity GLM as the pricing baseline for this study.
- The Tweedie XGBoost challenger did not demonstrate a material, stable
  improvement on validation and showed unstable calibration in sparse extremes.
- Further validation required before production: time-based split, larger sample,
  regularized/constrained challenger, segment-level review.
- Power BI comparison is labeled "model difference" (test split), not a filed or
  approved rate change.
- Random split does not establish future stability.
