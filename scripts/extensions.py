"""Do past-only group features or a graph network improve the two-stage benchmark model?

Validation days only: the rows of the test part are cut off before anything is computed. All
variants of a seed share the same first-stage risk scores. Predictions are kept in the cache, and
results/extensions.jsonl is rebuilt from them.

Usage: python -m scripts.extensions --seeds 0 1 2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from fraudgraph import temporal_gnn as gnn
from fraudgraph.data import load
from fraudgraph.groups import _amounts, group_features, group_risk_features
from fraudgraph.windows import risk_features
from scripts import benchmark as B

WEIGHTS = (0.2, 0.35, 0.5)          # share of the graph network in the blend
TOP, SAMPLE = 96, 60_000


def saved(path, make):
    if not path.exists():
        np.save(path, make())
    return np.load(path, mmap_mode="r")


def boosted(parts, y, a, b, seed):
    m, trees = B.fit(parts, y, a, b, seed, 4)
    return B.predict(m, parts, np.arange(a, b), trees)


def logit(s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def squash(Z):
    Z = np.nan_to_num(Z)
    return np.sign(Z) * np.log1p(np.abs(Z))


def network(df, parts, y, a, b, s1, near, amount, seed):
    """Graph network on the boosting model's most used inputs, the first-stage risk and raw fields."""
    u = np.random.default_rng(seed).random(a)
    tr = np.flatnonzero((y[:a] == 1) | (u < B.STAGE1_KEEP))
    Q = B.rows(parts, tr)
    m = xgb.train({**B.PARAMS, "nthread": 4, "seed": seed},
                  xgb.QuantileDMatrix(Q, y[tr], max_bin=B.PARAMS["max_bin"]), 150)
    gain = m.get_score(importance_type="total_gain")
    keep = sorted(int(k[1:]) for k in sorted(gain, key=gain.get)[::-1][:TOP])
    Z = squash(Q[:, keep])
    mean, sd = Z.mean(0), Z.std(0) + 1e-3
    X = np.empty((b, len(keep)), np.float32)
    for i in range(0, b, B.CHUNK):
        rows = np.arange(i, min(b, i + B.CHUNK))
        X[rows] = np.clip((squash(B.rows(parts, rows)[:, keep]) - mean) / sd, -5, 5)
    kinds = [pd.get_dummies(df[c]).to_numpy(np.float32) for c in ("format", "cur_paid")]
    X = np.column_stack([X, logit(s1) / 5, *kinds, df["minute"] % 1440 / 1440,
                         np.clip(amount, -5, 5) / 3]).astype(np.float32)
    g = gnn.Graph(X, near, df["minute"].to_numpy(), amount)
    some = np.random.default_rng(9).choice(np.arange(a, b), SAMPLE, replace=False)
    va = np.unique(np.r_[a + np.flatnonzero(y[a:] == 1), some])
    weight = np.where(y[va] == 1, 1, (b - a) / SAMPLE)

    def evaluate(model):
        model.eval()
        with torch.no_grad():
            s = np.concatenate([gnn.forward(model, g, va[i:i + 4000]).numpy()
                                for i in range(0, len(va), 4000)])
        return average_precision_score(y[va], s, sample_weight=weight)

    model, _ = gnn.train(g, y, np.arange(a), seed, evaluate, say=print)
    return gnn.score_all(model, g, start=a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ibm")
    ap.add_argument("--benchmark", default="cache/benchmark")
    ap.add_argument("--cache", default="cache/extensions")
    ap.add_argument("--out", default="results/extensions.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    torch.set_num_threads(4)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    df = load(args.data, last_day=99)
    a, b = int(0.6 * len(df)), int(0.8 * len(df))
    df = df.iloc[:b].copy()
    y, train = df["y"].to_numpy(), np.arange(b) < a
    F = [np.load(f"{args.benchmark}/{k}.npy", mmap_mode="r")[:b]
         for k in ("first", "windows", "patterns", "raw")]
    shape = saved(cache / "shape.npy", lambda: group_features(df, train)[0])
    near, out = None, []
    for seed in args.seeds:
        s1 = saved(cache / f"s1_{seed}.npy",
                   lambda: B.first_stage(F[:3], y, df["src"].to_numpy(), a, seed, 4))
        two = F + [risk_features(df, s1)]
        risk = group_risk_features(df, train, s1)[0]
        S = {name: saved(cache / f"{file}_{seed}.npy", lambda: boosted(parts, y, a, b, seed))
             for name, file, parts in (
                 ("two-stage model", "risk", two),
                 ("+ group shape", "shape", two + [shape]),
                 ("+ group risk", "grouprisk", two + [risk]),
                 ("+ group shape and risk", "both", two + [shape, risk]))}
        if not (cache / f"gnn_{seed}.npy").exists() and near is None:
            near = gnn.neighbours(df)
        S["graph network alone"] = saved(cache / f"gnn_{seed}.npy", lambda: network(
            df, two, y, a, b, s1, near, _amounts(df, train), seed))
        for w in WEIGHTS:
            S[f"two-stage model, {w:.0%} graph network"] = (
                (1 - w) * logit(S["two-stage model"]) + w * logit(S["graph network alone"]))
        for name, s in S.items():
            r = B.scores(y[a:], s, B.best_threshold(y[a:], s))
            out.append(dict(model=name, seed=seed, part="validation",
                            **{k: float(v) for k, v in r.items()}))
            print(out[-1], flush=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in out))


if __name__ == "__main__":
    main()
