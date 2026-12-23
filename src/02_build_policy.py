"""Reconcile keys, aggregate claims, audit, and write a seeded split.

Run from the project root:
    python src/02_build_policy.py
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

RAW, PROC, REP = Path("data/raw"), Path("data/processed"), Path("reports")
for p in (PROC, REP):
    p.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
for name in ("freq", "sev"):
    path = (RAW / f"{name}.csv").as_posix()
    con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv_auto('{path}')")

# ---- reconcile keys ------------------------------------------------------
n_freq = con.execute("SELECT COUNT(*) FROM freq").fetchone()[0]
n_sev  = con.execute("SELECT COUNT(*) FROM sev").fetchone()[0]
print(f"freq rows: {n_freq:,}   sev rows: {n_sev:,}")

dup = con.execute(
    "SELECT COUNT(*) FROM (SELECT IDpol FROM freq GROUP BY IDpol HAVING COUNT(*) > 1)"
).fetchone()[0]
print("duplicate IDpol in freq:", dup)
assert dup == 0, "freq must have exactly one row per policy"

bad = con.execute(
    """SELECT
         (SELECT COUNT(*) FROM freq WHERE IDpol IS NULL OR IDpol <> FLOOR(IDpol)) AS bad_freq,
         (SELECT COUNT(*) FROM sev  WHERE IDpol IS NULL OR IDpol <> FLOOR(IDpol)) AS bad_sev"""
).fetchone()
print("non-integer or null IDpol (freq, sev):", bad)

unmatched_freq = con.execute(
    """SELECT COUNT(*) FROM freq f
       LEFT JOIN sev s USING (IDpol) WHERE s.IDpol IS NULL"""
).fetchone()[0]
unmatched_sev = con.execute(
    """SELECT COUNT(DISTINCT s.IDpol) FROM sev s
       LEFT JOIN freq f USING (IDpol) WHERE f.IDpol IS NULL"""
).fetchone()[0]
print("freq policies with no severity row:", unmatched_freq)
print("severity IDs not in freq (quarantine):", unmatched_sev)

invalid = con.execute(
    "SELECT COUNT(*) FROM sev WHERE ClaimAmount <= 0 OR ClaimAmount IS NULL"
).fetchone()[0]
print("non-positive or null ClaimAmount:", invalid)

mismatch = con.execute(
    """WITH s AS (SELECT IDpol, COUNT(*) AS n FROM sev
                  WHERE ClaimAmount > 0 GROUP BY IDpol)
       SELECT COUNT(*) FROM freq f LEFT JOIN s USING (IDpol)
       WHERE f.ClaimNb <> COALESCE(s.n, 0)"""
).fetchone()[0]
print("policies where ClaimNb != positive severity rows:", mismatch)

# ---- aggregate then left join --------------------------------------------
sql = Path("src/02_policy.sql").read_text().strip().rstrip(";")
policy = con.execute(sql).df()
assert len(policy) == n_freq, "left join changed the number of policies"
print("policy rows:", len(policy))

# ---- audit and split -----------------------------------------------------
summary = {
    "policies": len(policy),
    "exposure": policy["Exposure"].sum(),
    "claimnb": policy["ClaimNb"].sum(),
    "paid_n": policy["paid_n"].sum(),
    "loss": policy["loss"].sum(),
}
print(pd.Series(summary).to_string())

nonpos = int((policy["Exposure"] <= 0).sum())
over1  = int((policy["Exposure"] > 1).sum())
print("non-positive exposure:", nonpos, " exposure > 1:", over1)

policy = policy[policy["Exposure"] > 0].copy()

ids = np.sort(policy["IDpol"].unique())
rng = np.random.default_rng(42)
rng.shuffle(ids)
n = len(ids)
i70, i85 = int(0.70 * n), int(0.85 * n)
split = pd.DataFrame({
    "IDpol": ids,
    "split": np.where(np.arange(n) < i70, "train",
              np.where(np.arange(n) < i85, "valid", "test")),
})
split.to_csv(PROC / "split.csv", index=False)
policy = policy.merge(split, on="IDpol", how="left")
policy.to_csv(PROC / "policy.csv", index=False)
print("split sizes:", split["split"].value_counts().to_dict())

# Aggregate before dividing so short policies receive their actual exposure weight.
by_age = (policy.groupby("VehAge", as_index=False)
          .agg(policies=("IDpol", "count"),
               exposure=("Exposure", "sum"),
               paid_claims=("paid_n", "sum"),
               paid_loss=("loss", "sum")))
by_age["cost_per_vehicle_year"] = by_age["paid_loss"] / by_age["exposure"]
by_age.to_csv(REP / "vehicle_age_summary.csv", index=False)
print(by_age.head(10).to_string(index=False))

audit = pd.DataFrame([
    ("freq_rows", n_freq),
    ("sev_rows", n_sev),
    ("duplicate_idpol_in_freq", dup),
    ("unmatched_freq_policies", unmatched_freq),
    ("severity_ids_not_in_freq", unmatched_sev),
    ("nonpositive_claim_amount", invalid),
    ("claimnb_mismatch_policies", mismatch),
    ("policy_rows", len(policy)),
    ("nonpositive_exposure", nonpos),
    ("exposure_gt_one", over1),
], columns=["metric", "value"])
audit.to_csv(REP / "audit.csv", index=False)
print("wrote reports/audit.csv and reports/vehicle_age_summary.csv")
