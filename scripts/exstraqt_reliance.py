"""Does a published model rely on the currency shortcut? ExSTraQt on HI-Small.

The features come from the authors' public code (github.com/mhaseebtariq/exstraqt, commit dd15862),
run separately and not copied here. This script repeats their training step (same parameters,
seeds, early stopping, 0.5 cut-off) on three sets of columns:
  full          everything; should reproduce the published F1 of 78.9
  no anomaly    without the anomaly scores, which were fitted on all node features
  no currency   also without every feature that carries a currency
"no anomaly" is the control: the anomaly scores contain currency information, so they have to go
as well, and their own effect must be known. Recall is split into the laundering that the currency
rule catches and the rest. Reliance means: without currency, recall falls on the first group much
more than on the second. This design was committed before any of its scores were computed.

Usage: python -m scripts.exstraqt_reliance --features <folder with *_features.parquet>
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from scripts.shortcut import COLS

CODES = "aud btc brl cad eur mxn rub inr sar ils chf gbp usd jpy cny".split()
CURRENCY = re.compile(rf"currenc|(^|_)({'|'.join(CODES)})(_|$)")
SETS = {"full": lambda c: True,
        "no anomaly": lambda c: "anomaly" not in c,
        "no currency": lambda c: "anomaly" not in c and not CURRENCY.search(c)}
PARAMS = dict(max_depth=6, scale_pos_weight=3, eta=0.3, subsample=1, colsample_bytree=0.5,
              num_parallel_tree=10, objective="binary:logistic", eval_metric="aucpr",
              disable_default_eval_metric=True, tree_method="hist")
SEEDS = (10, 20, 30, 40, 50)


def rule_flags(path):
    """The rule of scripts/shortcut.py for every line of the file, by line number from 1."""
    d = pl.scan_csv(path, has_header=True, new_columns=COLS, schema_overrides=[pl.String] * 11)
    d = d.with_row_index("transaction_id", offset=1).select(
        pl.col("transaction_id").cast(pl.Int64), ach=pl.col("format") == "ACH",
        payer=pl.concat_str("from_bank", "from_acc", separator="_").hash(), cur="cur_paid",
        t=pl.col("ts").str.to_datetime("%Y/%m/%d %H:%M"))
    return d.select("transaction_id", rule=pl.col("ach")
                    & (pl.col("t") > pl.col("t").min().over("payer"))
                    & (pl.col("t") == pl.col("t").min().over("payer", "cur"))).collect()


class Batches(xgb.DataIter):
    """Feed the feature files one by one, so that they never sit in memory together."""
    def __init__(self, files, columns, categories):
        super().__init__()
        self.files, self.columns, self.categories, self.i = files, columns, categories, 0

    def next(self, input_data):
        if self.i == len(self.files):
            return 0
        X, y, _ = read(self.files[self.i], self.columns, self.categories)
        input_data(data=X, label=y)
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def read(file, columns, categories):
    d = pl.read_parquet(file, columns=[*columns, "is_laundering", "transaction_id"])
    y, ids = d["is_laundering"].to_numpy().astype(np.float32), d["transaction_id"].to_numpy()
    X = d.select(pl.col(c).cast(pl.Enum(categories[c])) if c in categories
                 else pl.col(c).cast(pl.Float32) for c in columns).to_pandas()
    return X, y, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--trans", default="data/ibm/HI-Small_Trans.csv")
    ap.add_argument("--out", default="results/exstraqt_reliance.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    args = ap.parse_args()
    files = {p: sorted(Path(args.features, f"{p}_features.parquet").glob("*.parquet"))
             for p in ("train", "valid", "test")}
    schema = {p: pl.read_parquet_schema(f[0]) for p, f in files.items()}
    common = sorted(set.intersection(*(set(s) for s in schema.values()))
                    - {"is_laundering", "transaction_id"})
    text = [c for c in common if schema["train"][c] == pl.String]
    categories = {c: sorted(set().union(*(pl.scan_parquet(f).select(pl.col(c).drop_nulls().unique())
                                          .collect()[c] for f in files.values()))) for c in text}
    rule = rule_flags(args.trans)
    for name in args.sets:
        columns = [c for c in common if SETS[name](c)]
        print(name, len(columns), "columns; dropped:", [c for c in common if c not in columns], flush=True)
        d = xgb.QuantileDMatrix(Batches(files["train"], columns, categories), enable_categorical=True)
        v = xgb.QuantileDMatrix(Batches(files["valid"], columns, categories), ref=d,
                                enable_categorical=True)
        for seed in args.seeds:
            m = xgb.train({**PARAMS, "seed": seed, "nthread": 4}, d, 100, evals=[(v, "validation")],
                          early_stopping_rounds=10, verbose_eval=False)
            y, s, ids = [], [], []
            for f in files["test"]:
                X, a, b = read(f, columns, categories)
                y.append(a), ids.append(b)
                s.append(m.predict(xgb.DMatrix(X, enable_categorical=True),
                                   iteration_range=(0, max(m.best_iteration, 1))))
            t = pl.DataFrame({"transaction_id": np.concatenate(ids).astype(np.int64),
                              "y": np.concatenate(y) == 1, "hit": np.concatenate(s) > 0.5})
            t = t.join(rule, on="transaction_id", how="left")
            tp, by_rule, rest = (t["y"] & t["hit"]).sum(), t.filter("y", "rule"), t.filter("y", ~pl.col("rule"))
            r = dict(columns=name, seed=seed, n_columns=len(columns), rounds=m.best_iteration,
                     f1=2 * tp / (t["hit"].sum() + t["y"].sum()), precision=tp / max(t["hit"].sum(), 1),
                     recall=tp / t["y"].sum(), recall_rule=by_rule["hit"].mean(), n_rule=len(by_rule),
                     recall_rest=rest["hit"].mean(), n_rest=len(rest), n=len(t))
            with open(args.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)


if __name__ == "__main__":
    main()
