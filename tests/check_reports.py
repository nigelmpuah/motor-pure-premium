"""Reconcile the aggregate motor reports without downloading individual policies."""
from math import isclose
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    return pd.read_csv(REPORTS / f"{name}.csv")


def same(left, right):
    assert isclose(left, right, rel_tol=1e-10, abs_tol=1e-6), (left, right)


def main():
    audit = read("audit").set_index("metric").value
    vehicle = read("vehicle_age_summary")
    same(audit.freq_rows, audit.policy_rows)
    same(vehicle.policies.sum(), audit.policy_rows)
    same(vehicle.paid_claims.sum(), 26444)
    same(vehicle.paid_loss.sum(), 59909216.50)
    same(vehicle.exposure.sum(), 358499.445463)
    scores = read("model_scores_v1").set_index(["split", "model"])
    lift = read("double_lift_v1")
    assert sorted(lift.decile) == list(range(1, 11))
    total = lift.sum()
    same(total.claims, 3964)
    same(total.loss, 7429765.30)
    for model, col in [("glm", "glm_pred"), ("xgboost", "xgb_pred")]:
        same(total.loss / total[col], scores.loc[("test", model), "obs_pred_ratio"])

    segments = read("segment_summary")
    assert set(segments.segment_type) == {"Area", "Region", "VehAgeBand"}
    assert not segments.duplicated(["segment_type", "segment"]).any()
    for _, group in segments.groupby("segment_type"):
        same(group.policies.sum(), 101702)
        for col in ["claims", "exposure", "loss", "glm_pred", "xgb_pred"]:
            same(group[col].sum(), total[col])

    ages = segments[segments.segment_type == "VehAgeBand"].set_index("segment")
    calibration = read("calibration_by_age_v1").set_index("age_band")
    assert set(ages.index) == set(calibration.index)
    for label, row in ages.iterrows():
        for col in ["exposure", "loss", "glm_pred", "xgb_pred"]:
            same(row[col], calibration.loc[label, col])
    for table in ["model_scores", "double_lift", "calibration_by_age"]:
        pd.testing.assert_frame_equal(read(table), read(table + "_v1"))
    print(f"PASS | {int(audit.policy_rows):,} policies | {int(vehicle.paid_claims.sum()):,} paid claims")
    print(f"PASS | Three segment views and ten deciles agree on {total.exposure:,.2f} test vehicle-years")
    print(f"Test loss in EUR | paid {total.loss:,.2f} | GLM {total.glm_pred:,.2f} | XGBoost {total.xgb_pred:,.2f}")


if __name__ == "__main__":
    main()
