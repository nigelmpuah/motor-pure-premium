"""Fetch the two OpenML motor datasets and preserve the raw files."""
from pathlib import Path
from sklearn.datasets import fetch_openml

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

for data_id, name in [(41214, "freq"), (41215, "sev")]:
    bunch = fetch_openml(data_id=data_id, as_frame=True)
    df = bunch.frame
    out = RAW / f"{name}.csv"
    df.to_csv(out, index=False)
    print(f"{name}: {df.shape[0]:,} rows, {df.shape[1]} cols -> {out}")
    print("  columns:", list(df.columns))
