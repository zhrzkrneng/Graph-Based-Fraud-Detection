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

The full table (about 800 columns, 5 million rows) does not fit in 16 GB, so node, edge and
transaction features are kept apart and joined batch by batch, with the authors' column names.

Needs xgboost 3.1.2, the authors' version: 3.5.0 starts from a much lower base score, and with it the
"full" run did not reproduce the paper (test F1 .27, seed 10). Fixed on validation data.

Usage: python -m scripts.exstraqt_reliance --features <folder>
The folder holds {train,valid,test}_{nodes,edges,trx}.parquet.
With 16 GB, run one set per process (--sets "no currency"). Finished seeds are skipped.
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
# Empty cells get a value below all others. A matrix without gaps needs 1 byte per cell instead of 4.
# XGBoost then cannot choose on which side of a split empty cells go: they go with the low values.
MISSING = -1e30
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


class Split:
    """One part of the data: transactions, with the features of their edge and of both accounts."""
    def __init__(self, folder, part):
        nodes, edges, trx = (pl.read_parquet(Path(folder, f"{part}_{k}.parquet"))
                             for k in ("nodes", "edges", "trx"))
        ends = trx.select("source", "target")
        at = nodes.select(key="key").with_row_index("i")
        self.src, self.tgt = (ends.join(at, left_on=c, right_on="key", how="left", maintain_order="left")["i"]
                              .to_numpy() for c in ("source", "target"))
        at = edges.select("source", "target").with_row_index("i")
        self.edge = ends.join(at, on=["source", "target"], how="left", maintain_order="left")["i"].to_numpy()
        self.y = trx["is_laundering"].cast(pl.Float32).to_numpy()
        self.ids = trx["transaction_id"].cast(pl.Int64).to_numpy()
        self.nodes = nodes.drop("key").cast(pl.Float32)
        self.edges = edges.drop("source", "target").cast(pl.Float32)
        self.trx = trx.drop("source", "target", "is_laundering", "transaction_id")
        # where each column comes from, named as in the authors' joins
        self.where = {c: ("trx", c) for c in self.trx.columns}
        self.where |= {c: ("edges", c) for c in self.edges.columns}
        for c in self.nodes.columns:
            self.where[f"{c}_target" if c in self.edges.columns else c] = ("tgt", c)
            self.where[f"{c}_source"] = ("src", c)
        self.where |= {f"anomaly_scores_{k}": ("anomaly", k) for k in ("diff", "min", "max", "mean")}
        score = self.nodes["anomaly_score"].to_numpy()
        t, f = score[self.tgt], score[self.src]
        self.anomaly = {"diff": t - f, "min": np.minimum(t, f), "max": np.maximum(t, f), "mean": (t + f) / 2}

    def batch(self, rows, columns, categories):
        X = np.empty((len(rows), len(columns)), np.float32)
        for j, name in enumerate(columns):
            table, c = self.where[name]
            if table in ("src", "tgt"):
                X[:, j] = self.nodes[c].to_numpy()[getattr(self, table)[rows]]
            elif table == "edges":
                X[:, j] = self.edges[c].to_numpy()[self.edge[rows]]
            elif table == "anomaly":
                X[:, j] = self.anomaly[c][rows]
            else:
                v = self.trx[c]
                if name in categories:
                    v = v.cast(pl.Enum(categories[name])).to_physical()
                X[:, j] = v.cast(pl.Float32).to_numpy()[rows]
        return np.nan_to_num(X, copy=False, nan=MISSING)

    def batches(self, size=250_000):
        return [np.arange(i, min(i + size, len(self.y))) for i in range(0, len(self.y), size)]


class Batches(xgb.DataIter):
    """Feed a split batch by batch, so that the joined table never sits in memory."""
    def __init__(self, split, columns, categories):
        super().__init__()
        self.split, self.columns, self.categories, self.i = split, columns, categories, 0

    def next(self, input_data):
        parts = self.split.batches()
        if self.i == len(parts):
            return 0
        rows = parts[self.i]
        input_data(data=self.split.batch(rows, self.columns, self.categories), label=self.split.y[rows],
                   **types(self.columns, self.categories))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def types(columns, categories):
    return dict(feature_names=columns, feature_types=["c" if c in categories else "float" for c in columns])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--trans", default="data/ibm/HI-Small_Trans.csv")
    ap.add_argument("--out", default="results/exstraqt_reliance.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    args = ap.parse_args()
    assert xgb.__version__ == "3.1.2", "use the authors' xgboost version"
    common, text = None, {}
    for part in ("train", "valid", "test"):
        split = Split(args.features, part)
        common = set(split.where) if common is None else common & set(split.where)
        for c in split.trx.columns:
            if split.trx[c].dtype == pl.String:
                text.setdefault(c, set()).update(split.trx[c].drop_nulls().unique())
        del split
    common, categories = sorted(common), {c: sorted(v) for c, v in text.items()}
    rule = rule_flags(args.trans)
    done = {(r["columns"], r["seed"]) for r in map(json.loads, open(args.out))} if Path(args.out).exists() else set()
    for name in args.sets:
        seeds = [x for x in args.seeds if (name, x) not in done]
        if not seeds:
            continue
        d = v = m = None  # free the previous set's tables before building the next
        columns = [c for c in common if SETS[name](c)]
        print(name, len(columns), "columns; dropped:", [c for c in common if c not in columns], flush=True)
        d = xgb.QuantileDMatrix(Batches(Split(args.features, "train"), columns, categories), enable_categorical=True)
        v = xgb.QuantileDMatrix(Batches(Split(args.features, "valid"), columns, categories), ref=d,
                                enable_categorical=True)
        for seed in seeds:
            m = xgb.train({**PARAMS, "seed": seed, "nthread": 4}, d, 100, evals=[(v, "validation")],
                          early_stopping_rounds=10, verbose_eval=5)
            test = Split(args.features, "test")
            s = np.concatenate([m.predict(
                xgb.DMatrix(test.batch(rows, columns, categories), enable_categorical=True,
                            **types(columns, categories)),
                iteration_range=(0, max(m.best_iteration, 1))) for rows in test.batches()])
            t = pl.DataFrame({"transaction_id": test.ids,
                              "y": test.y == 1, "hit": s > 0.5})
            del test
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
