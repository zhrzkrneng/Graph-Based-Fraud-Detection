"""Offline version of the benchmark model, for a like-for-like comparison with offline methods.

Transactions may see later transactions of their own part (see fraudgraph/offline.py), so this
model reviews past payments; it cannot stop one. The main model stays the past-only one.

Models, each adding to the previous one:
  offline windows  past-only features + later windows, patterns and groups on both sides
  offline risk     + first-stage risk of earlier and later transactions
  offline two      + a second round: risk scores of the previous model instead of the first stage

Without --test the rows of the test part are cut off before anything is computed. The model that is
reported is the one with the highest mean validation F1, fixed before any test score is read:
"offline risk" (results/offline_selection.jsonl).

Usage: python -m scripts.offline --seeds 0 1 2 --out results/offline_selection.jsonl
       python -m scripts.offline --test --models "offline risk"
       (add --name LI-Small --benchmark cache/benchmark_li for the second data set)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fraudgraph.data import LAST_DAY, load
from fraudgraph.offline import N_WINDOW, later_risk_features, later_windows, shape_features
from fraudgraph.windows import risk_features
from scripts import benchmark as B

MODELS = ("offline windows", "offline risk", "offline two")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ibm")
    ap.add_argument("--name", default="HI-Small", choices=["HI-Small", "LI-Small"])
    ap.add_argument("--benchmark", default="cache/benchmark")
    ap.add_argument("--cache", default="cache/offline")
    ap.add_argument("--out", default="results/offline.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    cache = Path(args.cache) / f"{args.name}{'_test' if args.test else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    df = load(args.data, last_day=99, name=args.name)
    a, b = int(0.6 * len(df)), int(0.8 * len(df))
    cuts = (0, a, b, len(df)) if args.test else (0, a, b)
    df = df.iloc[:cuts[-1]].copy()
    n, y, train = len(df), df["y"].to_numpy(), np.arange(len(df)) < a
    if not (cache / "shape.npy").exists():
        t0 = time.time()
        W = np.lib.format.open_memmap(cache / "later.npy", "w+", np.float32, (n, N_WINDOW))
        later_windows(df, train, cuts, W)
        W.flush()
        del W
        np.save(cache / "shape.npy", shape_features(df, train, cuts))
        print("features", round(time.time() - t0), "s", flush=True)
    past = [np.load(f"{args.benchmark}/{k}.npy", mmap_mode="r")[:n]
            for k in ("first", "windows", "patterns", "raw")]
    base = past + [np.load(cache / f"{k}.npy", mmap_mode="r") for k in ("later", "shape")]
    evals = {"validation": (np.arange(n) >= a) & (np.arange(n) < b)}
    if args.test:
        evals["test"] = np.arange(n) >= b
        evals["test, without days after the 10th"] = evals["test"] & (df["day"] <= LAST_DAY).to_numpy()
    after, payer = np.arange(a, n), df["src"].to_numpy()
    df = df[["src", "dst", "minute", "amt_paid", "cur_paid", "format", "from_bank"]]

    def with_risk(s):
        np.save(cache / "risk.npy", np.hstack([risk_features(df, s),
                                               later_risk_features(df, train, s, cuts)]))
        return base + [np.load(cache / "risk.npy", mmap_mode="r")]

    for seed in args.seeds:
        s1 = None
        for name in MODELS:
            if name not in args.models and not (name == "offline risk" and "offline two" in args.models):
                continue
            t0, parts = time.time(), base
            if name != "offline windows":
                if s1 is None:
                    s1 = B.first_stage(base, y, payer, a, seed, 4)
                parts = with_risk(s1)
                if name == "offline two":
                    parts = with_risk(B.first_stage(parts, y, payer, a, 50 + seed, 4))
            if name not in args.models:
                continue
            m, trees = B.fit(parts, y, a, b, seed, 4)
            s = np.zeros(n, np.float32)
            s[after] = B.predict(m, parts, after, trees)
            np.save(cache / f"{name.replace(' ', '_')}_{seed}.npy", s[a:])
            th = B.best_threshold(y[a:b], s[a:b])
            for part, k in evals.items():
                r = dict(data=args.name, model=name, seed=seed, part=part, threshold=th,
                         **{q: float(v) for q, v in B.scores(y[k], s[k], th).items()},
                         seconds=round(time.time() - t0, 1), trees=trees)
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(r, flush=True)


if __name__ == "__main__":
    main()
