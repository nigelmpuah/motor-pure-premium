"""Build pricing note PDF/MD, Power BI segment CSV, and DAX notes."""
from datetime import date
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import pandas as pd

DATA = Path("data/processed")
REP = Path("reports")
REP.mkdir(exist_ok=True)


def pick(*paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing: {paths}")


def fmt_val(v):
    fv = float(v)
    if fv.is_integer():
        return f"{int(fv):,}"
    return f"{fv:,.4f}"


def score_lines(df):
    lines = [f"{'model':<14}{'obs/pred':>10}{'deviance':>12}"]
    for _, r in df.iterrows():
        lines.append(
            f"{str(r['model']):<14}"
            f"{r['obs_pred_ratio']:>10.4f}"
            f"{r['weighted_deviance']:>12.4f}"
        )
    return lines


def wrap(s, width=96):
    s = str(s)
    if len(s) <= width:
        return [s]
    out = []
    while len(s) > width:
        cut = s.rfind(" ", 0, width)
        if cut <= 0:
            cut = width
        out.append(s[:cut])
        s = s[cut:].lstrip()
    if s:
        out.append(s)
    return out


def add_page(pdf, title, lines):
    lines = list(lines)
    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor("white")
    left, top = 0.06, 0.955
    fig.text(left, top, title, fontsize=14, weight="bold", va="top")
    y = top - 0.045
    step = 0.0185
    for raw in lines:
        for line in wrap(raw):
            if y < 0.035:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.5, 11))
                fig.patch.set_facecolor("white")
                fig.text(left, top, title + " (cont.)",
                         fontsize=14, weight="bold", va="top")
                y = top - 0.045
            fig.text(left, y, line, fontsize=8.5, va="top",
                     family="monospace")
            y -= step
    pdf.savefig(fig)
    plt.close(fig)


policy = pd.read_csv(DATA / "policy.csv")
audit = pd.read_csv(REP / "audit.csv")
scores_v1 = pd.read_csv(pick(REP / "model_scores_v1.csv",
                             REP / "model_scores.csv"))
test_v1 = pd.read_csv(pick(DATA / "test_predictions_v1.csv",
                           DATA / "test_predictions.csv"))
lift_v1 = pd.read_csv(pick(REP / "double_lift_v1.csv",
                           REP / "double_lift.csv"))
cal_v1 = pd.read_csv(pick(REP / "calibration_by_age_v1.csv",
                          REP / "calibration_by_age.csv"))
lift_png = pick(REP / "double_lift_v1.png", REP / "double_lift.png")

v2_scores_path = REP / "model_scores_v2.csv"
v2_grid_path = REP / "xgb_grid_validation_v2.csv"
scores_v2 = pd.read_csv(v2_scores_path) if v2_scores_path.exists() else None
grid_v2 = pd.read_csv(v2_grid_path) if v2_grid_path.exists() else None

split = (policy.groupby("split")
         .agg(policies=("IDpol", "count"),
              exposure=("Exposure", "sum"),
              claims=("paid_n", "sum"),
              loss=("loss", "sum"))
         .reindex(["train", "valid", "test"]).reset_index())
split["observed_rate"] = split["loss"] / split["exposure"]

t = test_v1.copy()
t["VehAgeBand"] = pd.cut(
    t["VehAge"], bins=[-1, 1, 5, 10, 20, 10**9],
    labels=["0-1", "2-5", "6-10", "11-20", "20+"])
t["glm_pred"] = t["Exposure"] * t["glm"]
t["xgb_pred"] = t["Exposure"] * t["xgboost"]

age_order = {"0-1": 1, "2-5": 2, "6-10": 3, "11-20": 4, "20+": 5}
rows = []
for seg_type, col in [("Area", "Area"), ("Region", "Region"),
                      ("VehAgeBand", "VehAgeBand")]:
    g = (t.groupby(col, dropna=False, observed=True)
         .agg(policies=("IDpol", "count"),
              exposure=("Exposure", "sum"),
              claims=("paid_n", "sum"),
              loss=("loss", "sum"),
              glm_pred=("glm_pred", "sum"),
              xgb_pred=("xgb_pred", "sum"))
         .reset_index().rename(columns={col: "segment"}))
    g.insert(0, "segment_type", seg_type)
    g["segment"] = g["segment"].astype(str)
    if seg_type == "VehAgeBand":
        g["_o"] = g["segment"].map(age_order).fillna(99)
        g = g.sort_values("_o").drop(columns="_o")
    else:
        g = g.sort_values("segment")
    g["observed_rate"] = g["loss"] / g["exposure"]
    g["glm_rate"] = g["glm_pred"] / g["exposure"]
    g["xgb_rate"] = g["xgb_pred"] / g["exposure"]
    g["model_diff_pct_xgb_vs_glm"] = (
        (g["xgb_rate"] / g["glm_rate"] - 1) * 100
    ).round(4)
    for c in ["observed_rate", "glm_rate", "xgb_rate"]:
        g[c] = g[c].round(4)
    rows.append(g)

seg = pd.concat(rows, ignore_index=True)
seg.to_csv(REP / "segment_summary.csv", index=False)

audit_lines = [f"{'metric':<32}{'value':>16}"]
for _, r in audit.iterrows():
    audit_lines.append(
        f"{str(r['metric']):<32}{fmt_val(r['value']):>16}"
    )

split_lines = [
    f"{'split':<6}{'policies':>10}{'exposure':>12}"
    f"{'claims':>9}{'loss':>15}{'rate':>10}"
]
for _, r in split.iterrows():
    split_lines.append(
        f"{r['split']:<6}{int(r['policies']):>10,}"
        f"{r['exposure']:>12,.1f}{int(r['claims']):>9,}"
        f"{r['loss']:>15,.1f}{r['observed_rate']:>10.2f}"
    )

lift_lines = [
    f"{'dec':>3}{'exposure':>11}{'claims':>8}{'loss':>13}"
    f"{'observed':>10}{'glm_rate':>10}{'xgb_rate':>10}"
]
for _, r in lift_v1.iterrows():
    lift_lines.append(
        f"{int(r['decile']):>3}{r['exposure']:>11,.1f}"
        f"{int(r['claims']):>8,}{r['loss']:>13,.1f}"
        f"{r['observed']:>10.2f}{r['glm_rate']:>10.2f}"
        f"{r['xgb_rate']:>10.2f}"
    )

cal_lines = [
    f"{'age_band':<8}{'exposure':>11}{'loss':>13}"
    f"{'observed':>10}{'glm_rate':>10}{'xgb_rate':>10}"
]
for _, r in cal_v1.iterrows():
    cal_lines.append(
        f"{str(r['age_band']):<8}{r['exposure']:>11,.1f}"
        f"{r['loss']:>13,.1f}{r['observed']:>10.2f}"
        f"{r['glm_rate']:>10.2f}{r['xgb_rate']:>10.2f}"
    )

if grid_v2 is not None:
    grid_lines = [
        f"{'depth':>5}{'rounds':>7}  {'model':<14}"
        f"{'obs/pred':>10}{'deviance':>12}"
    ]
    for _, r in grid_v2.iterrows():
        grid_lines.append(
            f"{int(r['max_depth']):>5}{int(r['nrounds']):>7}  "
            f"{str(r['model']):<14}"
            f"{r['obs_pred_ratio']:>10.4f}"
            f"{r['weighted_deviance']:>12.4f}"
        )
else:
    grid_lines = ["(xgb_grid_validation_v2.csv not found)"]

v1_val = scores_v1[scores_v1["split"] == "valid"]
v1_tst = scores_v1[scores_v1["split"] == "test"]

p1 = [
    "Project: motor-pure-premium",
    f"Generated: {date.today().isoformat()}",
    "Sources: OpenML 41214 (freMTPL2freq), 41215 (freMTPL2sev)",
    "",
    "EXECUTIVE SUMMARY",
    "Both the frequency-severity GLM and the Tweedie XGBoost",
    "challenger improve over the constant baseline on validation",
    "and test. The GLM captures most of the improvement. XGBoost",
    "adds only a marginal gain and shows unstable calibration in",
    "sparse extremes. A richer v2 feature set failed validation",
    "and was rejected. Recommendation: retain the GLM as the",
    "credible pricing baseline; require further validation before",
    "production use. This is a model comparison, not a filed or",
    "approved rate change.",
    "",
    "VALIDATION SCORES (model selection; lower deviance better)",
    *score_lines(v1_val),
    "",
    "TEST SCORES (opened after model choice was frozen)",
    *score_lines(v1_tst),
    "",
    "KEY LIMITATIONS",
    "- Random split does not establish future stability.",
    "- Test observed pure premium ~137.8 vs train baseline 176.5648;",
    "  all models overpredict in aggregate on test (obs/pred < 1).",
    "- Sparse 20+ vehicle-age band: exposure 804.3, observed 45.56.",
    "- Audit: 6 severity IDs not in freq; 9,117 ClaimNb mismatches;",
    "  1,224 policies with Exposure > 1 kept in base run.",
]

p2 = [
    "DATA AUDIT (reports/audit.csv)",
    *audit_lines,
    "",
    "SPLIT SUMMARY (seed 42; 70/15/15 by unique IDpol)",
    *split_lines,
    "",
    "HAND EXAMPLE CHECK",
    "tests/check_example.py printed:",
    "  Cost per vehicle-year 333.33. Duplicated exposure gives 250.00.",
    "Aggregating claims before left join prevents exposure duplication.",
    "",
    "DEFINITIONS",
    "- paid_n = count of positive ClaimAmount severity rows per policy.",
    "- ClaimNb kept for audit (sum 36,102 vs paid_n 26,444).",
    "- Non-positive exposure rows: 0; Exposure > 1 policies: 1,224.",
    "- Severity IDs not in freq: 6 (quarantined).",
]

p3 = [
    "MODEL V1 DESIGN (SELECTED)",
    "Baseline: train loss / train exposure = 176.5648 per vehicle-year.",
    "Frequency GLM: paid_n ~ VehAge + BonusMalus + Area +",
    "  offset(log(Exposure)); family = poisson(link='log').",
    "Severity GLM: I(loss/paid_n) ~ VehAge + BonusMalus + Area;",
    "  weights = paid_n; family = Gamma(link='log'); paid_n > 0.",
    "XGBoost: objective reg:tweedie; power 1.5; eta 0.05;",
    "  max_depth 3; seed 42; early stopping on validation.",
    "Reproducibility note: early stopping printed best iteration [86];",
    "  xgb.attributes(bst_cv)$best_iteration returned 65; scoring used",
    "  iteration_range c(1, 65). Choice frozen before opening test.",
    "",
    "VALIDATION SCORES",
    *score_lines(v1_val),
    "",
    "TEST SCORES",
    *score_lines(v1_tst),
    "",
    "METRICS",
    "obs/pred = sum(loss) / sum(Exposure * prediction).",
    ">1 means underprediction; <1 means overprediction.",
    "Deviance is power-1.5 Tweedie: 4*(y/sqrt(m) - 2*sqrt(y) + sqrt(m)),",
    "summed over exposure; lower is better.",
]

p4 = [
    "DOUBLE-LIFT ON TEST (v1, equal-exposure deciles)",
    *lift_lines,
    "",
    "CALIBRATION BY VEHICLE-AGE BAND (v1 test)",
    *cal_lines,
    "",
    "OBSERVATIONS",
    "- Decile 1: observed 219.44; GLM 392.49; XGBoost 177.51.",
    "- Decile 10: observed 194.74; GLM 144.95; XGBoost 288.01.",
    "- Sparse extremes can mislead; middle deciles mix over/under.",
    "- 20+ age band: exposure 804.3; observed 45.56; GLM 163.17; XGB 90.93.",
    "- Both models overpredict all age bands on test.",
]

if scores_v2 is not None:
    v2_val_lines = score_lines(scores_v2[scores_v2["split"] == "valid"])
    v2_tst_lines = score_lines(scores_v2[scores_v2["split"] == "test"])
else:
    v2_val_lines = ["(model_scores_v2.csv not found)"]
    v2_tst_lines = ["(model_scores_v2.csv not found)"]

p6 = [
    "APPENDIX A - V2 ATTEMPTED EXTENSION (REJECTED)",
    "Design: added VehAgeBand, DrivAgeBand, Region, log1p(Density).",
    "XGBoost grid depth {3,5} x rounds {100,300}, selected on validation.",
    "",
    "V2 XGBOOST VALIDATION GRID",
    *grid_lines,
    "",
    "V2 VALIDATION SCORES",
    *v2_val_lines,
    "",
    "V2 TEST SCORES",
    *v2_tst_lines,
    "",
    "REJECTION REASON",
    "- v2 validation deviance (GLM 132.4953; XGB 132.1761) was worse",
    "  than baseline (131.3476) and worse than v1 (126.1176 / 125.9431).",
    "- Adding Region/DrivAgeBand/VehAgeBand created sparse cells in the",
    "  Gamma severity GLM; XGBoost overfit with more depth/rounds.",
    "- glm_v2 happened to score better on test (108.3285), but selecting",
    "  it after validation failed would be test-set leakage.",
    "- v2 archived as an honest negative result; v1 remains selected.",
]

p7 = [
    "APPENDIX B - REPRODUCIBILITY",
    "Python 3.14.5 in .venv; R 4.5.2 with renv lockfile.",
    "",
    "COMMANDS (from project root)",
    "  python -m venv .venv && source .venv/bin/activate",
    "  python -m pip install -r requirements.txt",
    "  python tests/check_example.py",
    "  python src/01_fetch.py",
    "  python src/02_build_policy.py",
    "  python tests/test_split.py",
    "  Rscript src/03_fit.R",
    "  Rscript src/04_score.R",
    "  Rscript src/03_fit_v2.R",
    "  Rscript src/04_score_v2.R",
    "  python src/05_report.py",
    "",
    "MAIN OUTPUTS",
    "  reports/audit.csv, vehicle_age_summary.csv",
    "  reports/model_scores.csv (+_v1, _v2, _combined)",
    "  reports/double_lift.csv/png (+_v1, _v2)",
    "  reports/calibration_by_age.csv (+_v1, _v2)",
    "  reports/segment_summary.csv, pricing_note.pdf/md, powerbi_dax.txt",
    "  data/processed/policy.csv, split.csv, test_predictions.csv (+_v1, _v2)",
    "  model/fitted_models.rds (+_v1, _v2)",
]

with PdfPages(REP / "pricing_note.pdf") as pdf:
    add_page(pdf, "Motor Pure Premium - Pricing Recommendation", p1)
    add_page(pdf, "Data Audit and Denominators", p2)
    add_page(pdf, "Model Comparison (v1, selected)", p3)
    add_page(pdf, "Double-Lift and Calibration Checks (v1)", p4)
    if lift_png.exists():
        img = mpimg.imread(lift_png)
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0.06, 0.14, 0.88, 0.73])
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.5, 0.945, "Double-lift plot - test split (v1)",
                 ha="center", fontsize=14, weight="bold")
        fig.text(0.5, 0.915,
                 "Equal-exposure deciles sorted by XGBoost / GLM",
                 ha="center", fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
    add_page(pdf, "Appendix A - V2 Attempted Extension", p6)
    add_page(pdf, "Appendix B - Reproducibility", p7)


def block(lines):
    return "```text\n" + "\n".join(lines) + "\n```\n"


md = [
    "# Motor Pure Premium - Pricing Recommendation",
    f"Generated: {date.today().isoformat()}",
    "Selected model: v1 frequency-severity GLM; v2 rejected.",
    "",
    "## Executive summary",
    "Both models improve over baseline; GLM captures most gain;",
    "XGBoost adds only marginal gain and unstable extreme calibration;",
    "v2 failed validation and was rejected.",
    "Retain GLM as credible baseline; not a filed or approved price change.",
    "",
    "## Validation scores",
    block(score_lines(v1_val)),
    "## Test scores",
    block(score_lines(v1_tst)),
    "## Audit",
    block(audit_lines),
    "## Split summary",
    block(split_lines),
    "## Double-lift (v1)",
    block(lift_lines),
    "## Calibration by age (v1)",
    block(cal_lines),
    "## Appendix A - v2 rejected",
    block(grid_lines),
]
if scores_v2 is not None:
    md += [
        "### v2 validation",
        block(score_lines(scores_v2[scores_v2["split"] == "valid"])),
        "### v2 test",
        block(score_lines(scores_v2[scores_v2["split"] == "test"])),
    ]
md += [
    "## Limitations",
    "- Random split does not establish future stability.",
    "- Test observed rate lower than train baseline; models overpredict.",
    "- Sparse 20+ age band; audit mismatches in decisions.md.",
]
(REP / "pricing_note.md").write_text("\n".join(md))

dax_lines = [
    "Power BI measures (load reports/segment_summary.csv first):",
    "",
    "Observed Rate = DIVIDE(SUM(segment_summary[loss]), "
    "SUM(segment_summary[exposure]))",
    "GLM Rate = DIVIDE(SUM(segment_summary[glm_pred]), "
    "SUM(segment_summary[exposure]))",
    "XGB Rate = DIVIDE(SUM(segment_summary[xgb_pred]), "
    "SUM(segment_summary[exposure]))",
    "Model Difference % = DIVIDE([XGB Rate] - [GLM Rate], [GLM Rate])",
    "",
    'Chart label: "Model difference (test split) - not a filed or approved rate change."',
    "Filter one segment_type per visual: Area, Region, or VehAgeBand.",
]
(REP / "powerbi_dax.txt").write_text("\n".join(dax_lines))

print("wrote reports/pricing_note.pdf")
print("wrote reports/pricing_note.md")
print("wrote reports/segment_summary.csv")
print("wrote reports/powerbi_dax.txt")
