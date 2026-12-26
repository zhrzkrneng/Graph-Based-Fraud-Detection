"""Why does a random split favour graph features on IEEE-CIS?

Trains the same models on (a) a random split, scoring test rows separately for accounts
that do and do not occur in training, and (b) a split with no account in two parts.
Both cover the same days, so they differ from each other only in account overlap.
Usage: python -m scripts.check_split
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fraudgraph import ieee
from fraudgraph.metrics import evaluate
from fraudgraph.models import fit_xgb

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ieee")
    ap.add_argument("--out", default="results/runs_split_check.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    df = ieee.load(a.data)
    y, acc, m = df["isFraud"].to_numpy(), ieee.account_proxy(df), ieee.split_masks(df["TransactionDT"])
    F, g = ieee.build(df)
    F, g = F[g["graph"]].to_numpy(np.float32), {k: len(g[k]) for k in ("tx", "history", "graph")}
    del df
    rows = np.flatnonzero(m["train"] | m["val"] | m["test"])
    sizes = [int(m[k].sum()) for k in ("train", "val", "test")]
    out = Path(a.out)
    done = {(r["seed"], r["model"], r["split"]) for r in
            map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    for seed in a.seeds:
        shuffled = np.random.default_rng(seed).permutation(rows)      # same as run_ieee
        splits = {"random": np.split(shuffled, np.cumsum(sizes)[:-1]),
                  "account-disjoint": [rows[p] for p in ieee.grouped_split(acc[rows], sizes, seed)]}
        for split, (tr, va, te) in splits.items():
            known = np.isin(acc[te], acc[tr])
            for name, width in g.items():
                if (seed, name, split) in done:
                    continue
                s = fit_xgb(F[:, :width], y, tr, va, seed, threads=a.threads)(F[te, :width])
                parts = {"all": np.ones(len(te), bool)}
                if split == "random":
                    parts |= {"account in training": known, "account not in training": ~known}
                lines = []
                for part, k in parts.items():
                    lines.append(json.dumps(dict(
                        split=split, subset=part, seed=seed, model=name, n_test=int(k.sum()),
                        fraud_rate=float(y[te][k].mean()), **evaluate(y[te][k], s[k]))))
                with out.open("a") as f:
                    f.write("\n".join(lines) + "\n")
                print("\n".join(lines), flush=True)
