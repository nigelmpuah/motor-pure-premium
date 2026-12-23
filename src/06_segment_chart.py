"""Compare paid costs and annual model estimates by vehicle age."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def chart(source, out):
    df = pd.read_csv(source)
    order = ["0-1", "2-5", "6-10", "11-20", "20+"]
    age = df[df.segment_type == "VehAgeBand"].set_index("segment").loc[order]
    ink, grey = "#153246", "#506779"
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=.1, right=.98, top=.74, bottom=.21)
    fig.text(.05, .90, "Annual claim cost by vehicle age", color=ink, weight="bold", size=16)
    fig.text(.05, .83, "Test portfolio, grouped by age in years", color=grey, size=11)
    for i, (field, name, col) in enumerate([("observed_rate","Paid loss","#94afc1"),
                                             ("glm_rate","GLM","#b64b2e"),
                                             ("xgb_rate","XGBoost","#00766d")]):
        ax.bar([x + .24*(i-1) for x in range(5)], age[field], width=.22, label=name, color=col)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5ebef")
    ax.tick_params(length=0, colors=grey, pad=6)
    ax.set_ylabel("€ per vehicle-year", color=grey)
    ax.set_xticks(range(5), ["0–1","2–5","6–10","11–20","21+"])
    ax.legend(loc="lower right", bbox_to_anchor=(1,1), ncol=3, frameon=False, labelcolor=ink)
    fig.text(.05, .055, f"Vehicles over 20 account for {age.iloc[-1].exposure:,.1f} vehicle-years and "
             f"{int(age.iloc[-1].claims)} paid claims.", color=grey, size=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=170)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("reports/segment_summary.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chart(args.source, args.out)
