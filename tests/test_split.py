"""Check that the saved split assigns every policy to exactly one partition."""
import pandas as pd

policy = pd.read_csv("data/processed/policy.csv")
split = pd.read_csv("data/processed/split.csv")

assert split["IDpol"].is_unique
assert policy["IDpol"].is_unique
assert set(policy["IDpol"]) == set(split["IDpol"])
assert policy["split"].notna().all()
assert set(policy["split"]) <= {"train", "valid", "test"}

merged = policy.merge(split, on="IDpol", how="inner", suffixes=("", "_s"))
assert len(merged) == len(policy)
assert (merged["split"] == merged["split_s"]).all()
print("split checks passed:", policy["split"].value_counts().to_dict())
