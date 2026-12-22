# Motor Pure Premium

Pricing study on French motor liability policies using OpenML datasets `freMTPL2freq` (41214) and `freMTPL2sev` (41215). Compares a transparent frequency–severity GLM against a Tweedie boosted-tree (XGBoost) challenger on the same unseen policies, with audit checks, double-lift deciles, and calibration review.

## Business question

Can a new model improve the pure-premium estimate over a transparent frequency–severity GLM, and is any difference credible enough for a pricing analyst to use?

Target: pure premium per vehicle-year before expenses, profit, tax, or regulatory adjustments.

## Data

| Source | OpenML ID | Grain | Key | Rows |
|---|---:|---|---|---:|
| `freMTPL2freq` | 41214 | One motor insurance policy | `IDpol` | 678,013 |
| `freMTPL2sev` | 41215 | One individual claim payment | `IDpol` | 26,639 |

Raw files are saved under `data/raw/` and excluded from Git by `.gitignore`.

## Data audit highlights

- Duplicate `IDpol` in `freq`: **0**
- Policy rows after claim aggregation and left join: **678,013**
- Total exposure: **358,499.4 vehicle-years**
- Positive paid claims modeled (`paid_n`): **26,444**
- Total paid loss: **59,909,220**
- Severity IDs not in `freq` (quarantined): **6**
- Policies where `ClaimNb` != positive severity count: **9,117**
- Non-positive exposure rows: **0**
- Policies with `Exposure > 1`: **1,224** (kept in base run)

Full audit: `reports/audit.csv`

## Method

1. Aggregate positive `ClaimAmount` rows per `IDpol` in SQL, then left join to `freq` so exposure is never duplicated.
2. Define a paid claim as `ClaimAmount > 0`; model `paid_n` consistently in frequency and severity. Keep `ClaimNb` for audit.
3. Split unique `IDpol` values with seed 42 into 70% / 15% / 15%:
   - Train: **474,609**
   - Validation: **101,702**
   - Test: **101,702**
4. Fit three candidates:
   - **Baseline:** training loss / training exposure = **176.5648** per vehicle-year
   - **GLM:** Poisson frequency (`paid_n ~ VehAge + BonusMalus + Area + offset(log(Exposure))`) × Gamma severity (`I(loss / paid_n) ~ VehAge + BonusMalus + Area`, weights = `paid_n`)
   - **Challenger:** XGBoost Tweedie (`tweedie_variance_power = 1.5`, `eta = 0.05`, `max_depth = 3`, seed 42, early stopping on validation)
5. Freeze model choice on validation before opening the test split.

## Results (v1 — selected)

Metrics: `obs/pred = sum(loss) / sum(Exposure * prediction)` (closer to 1 is better calibrated in aggregate); exposure-weighted Tweedie deviance (lower is better).

### Validation

| Model | obs/pred | Weighted deviance |
|---|---:|---:|
| baseline | 0.8631 | 131.3476 |
| **GLM (selected)** | 0.8682 | **126.1176** |
| XGBoost | 0.9762 | 125.9431 |

### Test (opened after model choice was frozen)

| Model | obs/pred | Weighted deviance |
|---|---:|---:|
| baseline | 0.7803 | 117.1614 |
| **GLM (selected)** | 0.7935 | **111.6610** |
| XGBoost | 0.8852 | 111.1393 |

### Rejected extension (v2)

A richer feature set adding `VehAgeBand`, `DrivAgeBand`, `Region`, and `log1p(Density)` was tested and rejected:

- Validation deviance worsened vs baseline and v1 (`glm_v2` 132.4953; `xgboost_v2` 132.1761 vs baseline 131.3476 and v1 126.1176).
- Although `glm_v2` scored lower on test deviance (108.3285), selecting it after failing validation would be test-set leakage.
- v2 artifacts are archived (`*_v2.*`) as a documented negative result; v1 remains the selected model.

## Calibration and double-lift checks (v1 test)

- Decile 1 (lowest XGBoost/GLM): observed **219.44**, GLM **392.49**, XGBoost **177.51**.
- Decile 10 (highest XGBoost/GLM): observed **194.74**, GLM **144.95**, XGBoost **288.01**.
- Vehicle-age band `20+` is sparse (exposure **804.3**; observed rate **45.56**).

Full tables: `reports/double_lift_v1.csv`, `reports/calibration_by_age_v1.csv`, `reports/double_lift_v1.png`.

## Recommendation and limitations

- Retain the transparent frequency–severity GLM as the credible pricing baseline.
- The XGBoost challenger adds only a marginal deviance gain and shows unstable calibration in sparse extremes.
- All models overpredict in aggregate on the test split because test observed pure premium (~137.8) is lower than the training baseline (176.5648).
- A random split does not establish future stability; further validation (time-based split, regularized challenger, larger sample) is required before production use.
- Power BI segment comparison is labeled **"Model difference (test split) — not a filed or approved rate change."**

## Repository structure

```text
motor-pure-premium/
├── README.md
├── requirements.txt
├── renv.lock
├── docs/
│   ├── decisions.md
│   └── sources.csv
├── data/                 # git-ignored
│   ├── raw/
│   └── processed/
├── src/
│   ├── 01_fetch.py
│   ├── 02_policy.sql
│   ├── 02_build_policy.py
│   ├── 03_fit.R
│   ├── 04_score.R
│   ├── 03_fit_v2.R
│   ├── 04_score_v2.R
│   ├── 05_report.py
│   └── 06_segment_chart.py
├── tests/
│   ├── check_example.py
│   └── test_split.py
├── reports/
│   ├── audit.csv
│   ├── vehicle_age_summary.csv
│   ├── model_scores.csv (+_v1, _v2, _combined)
│   ├── double_lift.csv/png (+_v1, _v2)
│   ├── calibration_by_age.csv (+_v1, _v2)
│   ├── xgb_grid_validation_v2.csv
│   ├── segment_summary.csv
│   ├── powerbi_dax.txt
│   ├── powerbi_screenshot.png
│   └── pricing_note.pdf / pricing_note.md
└── model/
    └── (git-ignored: fitted_models.rds, _v1, _v2; regenerate with R scripts)

## Reproduce

Requires Python 3.14+ and R 4.5+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python tests/check_example.py
python src/01_fetch.py
python src/02_build_policy.py
python tests/test_split.py

Rscript src/03_fit.R
Rscript src/04_score.R
# Attempted extension (optional, archived as rejected):
Rscript src/03_fit_v2.R
Rscript src/04_score_v2.R

python src/05_report.py
python src/06_segment_chart.py

```

For R dependencies, restore with `Rscript -e 'renv::restore()'`.

## Key deliverables

- `reports/pricing_note.pdf` — pricing recommendation, audit, model comparison, calibration, rejected v2 appendix, reproducibility notes.
- `reports/audit.csv` — reconciliation counts.
- `reports/model_scores_combined.csv` — v1 vs v2 validation/test scores.
- `reports/double_lift_v1.png` — decile calibration plot.
- `reports/segment_summary.csv` + `reports/powerbi_dax.txt` — Power BI segment export and DAX measures.
