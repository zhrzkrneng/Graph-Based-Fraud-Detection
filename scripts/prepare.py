"""Build and cache features. Usage: python -m scripts.prepare --data data/ibm"""
import argparse
import json
from pathlib import Path

from fraudgraph.data import load, split_masks
from fraudgraph.features import build

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ibm")
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    out = Path(a.cache)
    out.mkdir(exist_ok=True)
    df = load(a.data)
    F, groups = build(df)
    df[["src", "dst", "day", "minute", "y", "pattern"]].to_parquet(out / "tx.parquet")
    F.to_parquet(out / "features.parquet")
    (out / "groups.json").write_text(json.dumps(groups))
    print(f"{len(df):,} transactions, {F.shape[1]} features")
    for k, m in split_masks(df["day"]).items():
        print(f"{k:5s} {m.sum():>9,} rows  {df['y'][m].sum():>5,} laundering")
        print("     ", df.loc[m & (df["y"] == 1), "pattern"].value_counts().to_dict())
