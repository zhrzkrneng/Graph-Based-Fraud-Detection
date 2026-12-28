"""Benchmark under the protocol of the AML paper (Altman et al., 2023): the first 60% of the
transactions for training, the next 20% for validation and the last 20% for testing, scored
with the F1 of the laundering class. Unlike the main experiments it keeps the last days.

Models, each adding to the previous one:
  first     the graph features of the main experiments
  windows   + look-back windows, ACH-only activity, amount matching, flow patterns, raw fields
  risk      + first-stage risk of the accounts' earlier transactions (two-stage model)
All features use strictly earlier transactions. Training labels are the only labels used for
fitting; validation days choose the number of trees and the decision threshold. The headline
model is the one with the highest mean validation F1, decided before any test score is read.

Usage: python -m scripts.benchmark            # validation scores only
       python -m scripts.benchmark --test     # also the test scores; run once, at the end
       python -m scripts.benchmark --test --no-currency   # ablation, made after the test run
       python -m scripts.benchmark --test --name LI-Small --cache cache/benchmark_li \\
              --out results/benchmark_li.jsonl     # second data set, same settings, scored once
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraudgraph.data import LAST_DAY, load
from fraudgraph.features import build
from fraudgraph.windows import (pattern_features, raw_features, risk_features, window_blocks,
                                window_features)

# Chosen on validation days (see results/benchmark_tuning.json).
PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=8,
              eta=0.04, subsample=0.8, colsample_bytree=0.4, min_child_weight=3, reg_lambda=5,
              max_bin=128)
KEEP_NEG, KEEP_NEG_VAL, STAGE1_KEEP, STAGE1_TREES, FOLDS = 0.25, 0.15, 0.06, 160, 4
CHUNK = 200_000


class Columns:
    """Some columns of an array on disk, read only when rows are requested."""
    def __init__(self, array, keep):
        self.array, self.keep, self.shape = array, np.asarray(keep), (len(array), len(keep))

    def __getitem__(self, idx):
        return self.array[idx][:, self.keep]


def without_currency_habit(F, df_head):
    """Remove every feature that says whether an account has used this currency before."""
    train = np.ones(len(df_head), bool)
    names = {"windows": window_features(df_head, train)[1], "raw": raw_features(df_head)[1]}
    out = dict(F)
    for k, cols in names.items():
        out[k] = Columns(F[k], [i for i, c in enumerate(cols)
                                if "same_currency" not in c and "currency_n" not in c
                                and c not in ("cur_paid", "cur_recv")])
    return out


def save_windows(path, df, train):
    out, width = None, 0
    for k, (block, _) in enumerate(window_blocks(df, train)):
        width = block.shape[1]
        if out is None:
            out = np.lib.format.open_memmap(path, "w+", np.float32, (len(df), 4 * width))
        out[:, k * width:(k + 1) * width] = block
    out.flush()


def rows(parts, idx, path=None):
    """The requested rows of all parts, in memory or, with a path, in a file on disk."""
    shape = (len(idx), sum(p.shape[1] for p in parts))
    X = (np.empty(shape, np.float32) if path is None
         else np.lib.format.open_memmap(path, "w+", np.float32, shape))
    j = 0
    for p in parts:
        for i in range(0, len(idx), CHUNK):
            X[i:i + CHUNK, j:j + p.shape[1]] = p[idx[i:i + CHUNK]]
        j += p.shape[1]
    return X


def predict(model, parts, idx, trees):
    return np.concatenate([model.inplace_predict(rows(parts, idx[i:i + CHUNK]),
                                                 iteration_range=(0, trees))
                           for i in range(0, len(idx), CHUNK)])


def fit(parts, y, a, b, seed, threads, path=None):
    """Boosting on a sample of normal rows; early stopping on validation rows.
    With a path, the sampled rows are kept in that file instead of in memory."""
    u = np.random.default_rng(seed).random(len(y))
    tr = np.flatnonzero((y[:a] == 1) | (u[:a] < KEEP_NEG))
    va = a + np.flatnonzero((y[a:b] == 1) | (u[a:b] < KEEP_NEG_VAL))
    d = xgb.QuantileDMatrix(rows(parts, tr, path), y[tr], max_bin=PARAMS["max_bin"])
    v = xgb.QuantileDMatrix(rows(parts, va, path), y[va], ref=d, max_bin=PARAMS["max_bin"],
                            weight=np.where(y[va] == 1, 1, 1 / KEEP_NEG_VAL))
    m = xgb.train({**PARAMS, "seed": seed, "nthread": threads}, d, 1200, evals=[(v, "val")],
                  early_stopping_rounds=60, verbose_eval=False)
    return m, m.best_iteration + 1


def first_stage(parts, y, payer, a, seed, threads):
    """Risk scores: out-of-fold by payer on training rows, mean of the fold models later on."""
    n, s = len(y), np.zeros(len(y), np.float32)
    fold = np.random.default_rng(1000 + seed).integers(0, FOLDS, payer.max() + 1)[payer]
    for k in range(FOLDS):
        u = np.random.default_rng(100 * seed + k).random(a)
        tr = np.flatnonzero((fold[:a] != k) & ((y[:a] == 1) | (u < STAGE1_KEEP)))
        d = xgb.QuantileDMatrix(rows(parts, tr), y[tr], max_bin=PARAMS["max_bin"])
        m = xgb.train({**PARAMS, "eta": 0.05, "seed": seed, "nthread": threads}, d, STAGE1_TREES)
        mine = np.flatnonzero(fold[:a] == k)
        s[mine] = predict(m, parts, mine, STAGE1_TREES)
        s[a:] += predict(m, parts, np.arange(a, n), STAGE1_TREES) / FOLDS
    return s


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    return float(t[np.argmax((2 * p * r / (p + r + 1e-12))[:-1])])


def scores(y, s, threshold):
    hit = s >= threshold
    tp = float((hit & (y == 1)).sum())
    p, r = tp / max(hit.sum(), 1), tp / y.sum()
    return dict(f1=2 * tp / float(hit.sum() + y.sum()), precision=p, recall=r,
                pr_auc=float(average_precision_score(y, s)), n=len(y), n_pos=int(y.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ibm")
    ap.add_argument("--name", default="HI-Small", choices=["HI-Small", "LI-Small"])
    ap.add_argument("--cache", default="cache/benchmark")
    ap.add_argument("--out", default="results/benchmark.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--no-currency", action="store_true")
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "rows.parquet").exists():
        df = load(args.data, last_day=99, name=args.name)
        train = np.arange(len(df)) < int(0.6 * len(df))
        np.save(cache / "first.npy", build(df)[0].to_numpy(np.float32))
        save_windows(cache / "windows.npy", df, train)
        np.save(cache / "patterns.npy", pattern_features(df)[0])
        np.save(cache / "raw.npy", raw_features(df)[0])
        df[["src", "dst", "minute", "day", "y", "pattern"]].to_parquet(cache / "rows.parquet")
        del df
    df = pd.read_parquet(cache / "rows.parquet")
    y, n = df["y"].to_numpy(), len(df)
    a, b = int(0.6 * n), int(0.8 * n)
    F = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in ("first", "windows", "patterns", "raw")}
    models, tag = ("first", "windows", "risk"), ""
    if args.no_currency:
        F = without_currency_habit(F, load(args.data, last_day=99, name=args.name).head(1000))
        models, tag = ("windows", "risk"), "_no_currency"
    evals = {"validation": np.arange(n) < b}
    evals["validation"][:a] = False
    if args.test:
        evals["test"] = np.arange(n) >= b
        evals["test, without days after the 10th"] = evals["test"] & (df["day"] <= LAST_DAY).to_numpy()
    later, total = np.arange(a, n if args.test else b), {}

    def report(name, seed, s, t0):
        th = best_threshold(y[a:b], s[a:b])
        for part, m in evals.items():
            r = dict(model=name.replace("risk", "risk" + tag).replace("windows", "windows" + tag),
                     seed=seed, part=part, threshold=th, **scores(y[m], s[m], th),
                     seconds=round(time.time() - t0, 1))
            with open(args.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)

    for seed in args.seeds:
        rich = [F["first"], F["windows"], F["patterns"], F["raw"]]
        for name in models:
            t0 = time.time()
            parts = [F["first"]] if name == "first" else rich
            if name == "risk":
                s1 = first_stage(rich[:3], y, df["src"].to_numpy(), a, seed, args.threads)
                parts = rich + [risk_features(df, s1)]
            m, trees = fit(parts, y, a, b, seed, args.threads)
            s = np.zeros(n, np.float32)
            s[later] = predict(m, parts, later, trees)
            report(name, seed, s, t0)
            total[name] = total.get(name, 0) + s / len(args.seeds)
    for name, s in total.items():
        report(f"{name}, mean of {len(args.seeds)} models", -1, s, time.time())


if __name__ == "__main__":
    main()
