"""Render the motor pricing note from aggregate results, with optional segment export."""
import argparse
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK = "#153246"
TEAL = "#00766d"
RED = "#b64b2e"
GREY = "#506779"
REP = Path("reports")


def segments():
    """Aggregate the same test policies along each dimension independently."""
    t = pd.read_csv("data/processed/test_predictions.csv")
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
    return seg


def draw_lift(ax, data):
    ax.bar(data.decile, data.observed, width=.65, color="#cbdce6", label="Paid loss")
    ax.scatter(data.decile, data.glm_rate, color=RED, zorder=3, s=35, label="GLM")
    ax.scatter(data.decile, data.xgb_rate, color=TEAL, zorder=3, marker="D", s=29, label="XGBoost")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, max(data.glm_rate.max(), data.xgb_rate.max(), data.observed.max()) * 1.1)
    ax.tick_params(length=0, labelsize=9, colors=GREY)
    ax.grid(axis="y", color="#e5ebef")
    ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=9, labelcolor=INK)
    ax.set_xlabel("Decile of XGBoost / GLM prediction, lowest to highest", color=GREY, fontsize=9)
    ax.set_ylabel("€ per vehicle-year", color=GREY, fontsize=9)


def report(out, seg):
    lift = pd.read_csv(REP / "double_lift.csv").sort_values("decile")
    scores = pd.read_csv(REP / "model_scores.csv").set_index(["split", "model"])
    extended = pd.read_csv(REP / "model_scores_v2.csv").set_index(["split", "model"])
    age = seg[seg.segment_type == "VehAgeBand"].set_index("segment")
    n = age.policies.sum()
    total = lift.sum()
    first, last = lift.iloc[0], lift.iloc[-1]
    old, young = age.loc["20+"], age.loc["0-1"]
    valid = scores.loc["valid"]
    test = scores.loc["test"]
    gain = 1 - valid.loc["xgboost", "weighted_deviance"] / valid.loc["glm", "weighted_deviance"]
    rows = []
    for key, title in [("baseline", "Training average"), ("glm", "GLM"), ("xgboost", "XGBoost")]:
        ratio = test.loc[key, "obs_pred_ratio"]
        prediction = total.loss / ratio
        rows.append([title, f"{valid.loc[key, 'weighted_deviance']:.2f}",
                     f"{test.loc[key, 'weighted_deviance']:.2f}", f"€{prediction/1e6:.2f}m",
                     f"{ratio:.4f}"])
    labels = ["Model", "Validation dev.", "Test dev.", "Predicted loss", "Paid / predicted"]
    lead = (f"Paid losses totaled €{total.loss/1e6:.2f}m across {n:,} test policies. "
            f"The GLM overestimated losses by €{(total.glm_pred-total.loss)/1e6:.2f}m. "
            f"XGBoost reduced that gap to €{(total.xgb_pred-total.loss)/1e6:.2f}m.")
    decision = (f"XGBoost lowered validation deviance by {gain:.2%} relative to the GLM. "
                "I kept the GLM as the benchmark because its frequency and severity components "
                "can be reviewed separately. Both estimates need a check against a later policy year.")
    spread = (f"In group 1, XGBoost estimated €{first.xgb_rate:.2f} against €{first.observed:.2f} paid per "
              f"vehicle-year. The GLM estimated €{first.glm_rate:.2f}. In group 10, the GLM was closer "
              f"at €{last.glm_rate:.2f} against €{last.observed:.2f} paid. XGBoost estimated €{last.xgb_rate:.2f}.")
    age_note = (f"For vehicles aged 0–1, XGBoost estimated €{young.xgb_rate:.2f}, just below the observed "
                f"€{young.observed_rate:.2f}. For vehicles over 20, both estimates exceeded the observed "
                f"€{old.observed_rate:.2f}. Only {int(old.claims)} paid claims supported that last estimate.")
    v2 = (f"Adding age bands, region and population density raised validation deviance to "
          f"{extended.loc[('valid','glm_v2'),'weighted_deviance']:.2f} for the GLM and "
          f"{extended.loc[('valid','xgboost_v2'),'weighted_deviance']:.2f} for XGBoost. "
          "Both scores were worse than the constant benchmark. I retained the original specification.")
    caption = (f"{int(total.claims):,} paid claims  /  {total.exposure:,.1f} vehicle-years  /  "
               f"€{total.loss/total.exposure:.2f} paid per vehicle-year")
    title = "Motor liability pricing review"
    subtitle = "Where the estimates diverge"
    md = [f"# {title}", lead, decision, caption, "| " + " | ".join(labels) + " |\n"
          + "| --- | ---: | ---: | ---: | ---: |\n"
          + "\n".join("| " + " | ".join(row) + " |" for row in rows),
          "Lower deviance is better. A ratio below one indicates overprediction.",
          f"## {subtitle}", "![Loss per vehicle-year by prediction ratio](model_comparison.png)",
          spread, age_note, "## Additional predictors", v2,
          "Source data from OpenML datasets 41214 and 41215. All comparisons use paid claim costs before expenses."]
    (out / "pricing_note.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.subplots_adjust(left=.10, right=.98, top=.82, bottom=.17)
    fig.text(.05, .9, "Paid and predicted loss by prediction ratio", color=INK, weight="bold", size=15)
    draw_lift(ax, lift)
    fig.savefig(out / "model_comparison.png", dpi=170)
    plt.close(fig)

    fig = plt.figure(figsize=(8.5, 11))
    def line(y, content, size=10, color=INK, bold=False, x=.075, right=False):
        fig.text(x, y, content, va="top", ha="right" if right else "left",
                 fontsize=size, color=color, weight="bold" if bold else "normal", linespacing=1.35)
    line(.954, "FRENCH MOTOR LIABILITY     /     PURE PREMIUM", 9, TEAL, True)
    line(.922, title, 23, INK, True)
    line(.864, fill(lead, 78), 11, INK, True)
    line(.808, fill(decision, 101), 10)
    line(.737, caption, 9, TEAL, True)
    for j, row in enumerate([labels] + rows):
        y = .699 - j*.028
        for i, cell in enumerate(row):
            line(y, cell, 9, GREY if not j else INK, j == 0, [.075,.442,.57,.743,.92][i], i > 0)
    line(.58, "Lower deviance is better. A ratio below one indicates overprediction.", 8.5, GREY)
    line(.536, subtitle, 14, INK, True)
    draw_lift(fig.add_axes([.14,.318,.78,.176]), lift)
    line(.257, fill(spread, 105), 9.5)
    line(.195, fill(age_note, 105), 9.5)
    line(.134, "Additional predictors", 11, TEAL, True)
    line(.109, fill(v2, 109), 9)
    line(.042, "OpenML   /   freMTPL2freq 41214   +   freMTPL2sev 41215       •       Test results before expenses and taxes", 8, GREY)
    fig.savefig(out / "pricing_note.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--segments", action="store_true", help="Aggregate local test predictions")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = segments() if args.segments else pd.read_csv(REP / "segment_summary.csv")
    if args.segments:
        data.to_csv(args.out / "segment_summary.csv", index=False)
    report(args.out, data)
    print("Saved pricing note and comparison chart in", args.out)
