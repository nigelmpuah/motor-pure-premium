# Reproducing the motor study

## Review the saved results

The pricing note and charts use aggregate CSV files. No individual policy records or fitted models are required for these checks. From the repository root, with pandas and Matplotlib installed, run

```bash
python tests/check_example.py
python tests/check_reports.py
python src/05_report.py --out review/note
python src/06_segment_chart.py --out review/vehicle_age.png
```

The first test uses two synthetic policies to show how a repeated exposure changes a cost estimate. The second reconciles three independent groupings of the same test policies with the decile totals, age table and published calibration ratios. The output paths must be new.

## Fit from the source data

The original environment used Python 3.14.5 and R 4.5.2. The Python dependencies are pinned in [requirements.txt](../requirements.txt) and the R packages in [renv.lock](../renv.lock).

The commands below use a separate working directory because the fitting scripts write to fixed relative paths. Run from the repository root on macOS or Linux with Git and R installed. The initial setup requires network access to the package repositories and OpenML.

```bash
work=$(mktemp -d)
git archive HEAD | tar -xf - -C "$work"
cd "$work"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
Rscript -e 'renv::restore(prompt = FALSE)'
python src/01_fetch.py
python src/02_build_policy.py
python tests/test_split.py
Rscript src/03_fit.R
Rscript src/04_score.R
cp reports/model_scores.csv reports/model_scores_v1.csv
cp reports/calibration_by_age.csv reports/calibration_by_age_v1.csv
cp reports/double_lift.csv reports/double_lift_v1.csv
cp reports/double_lift.png reports/double_lift_v1.png
Rscript src/03_fit_v2.R
Rscript src/04_score_v2.R
python src/05_report.py --segments --out review/note
python src/06_segment_chart.py --source review/note/segment_summary.csv --out review/vehicle_age.png
```

The copies preserve the first specification for the second fit's comparison step. The report uses the refreshed unversioned scores and lift table. The published selection reflects the original validation results. A new fit may produce different scores, particularly if the selected boosting round changes.

## Segment reporting

The [segment file](../reports/segment_summary.csv) contains three views of the same test policies. Filtering to one of `Area`, `Region` or `VehAgeBand` prevents triple counting. Rates divide summed loss by summed exposure within the chosen view. The [DAX measures](../reports/powerbi_dax.txt) support a Power BI report. The static age chart was rendered with Matplotlib.

Raw policy records, individual predictions and fitted objects stay local under `data/` and `model/`.
