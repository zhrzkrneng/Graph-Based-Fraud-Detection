"""Where does GraphSAGE lose accuracy between validation and test? Scores each day apart.

A diagnosis made after the main results; no setting was changed because of it.
Usage: python -m scripts.check_sage
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fraudgraph import models as M
from fraudgraph.data import TEST_DAYS, VAL_DAYS
from fraudgraph.metrics import evaluate
from scripts.run import Bench

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results/runs_sage_check.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    b = Bench(a.cache, Path(a.cache) / "unused.jsonl", a.threads)
    tr, va, day = b.masks["train"], b.masks["val"], b.df["day"].to_numpy()
    for seed in a.seeds:
        scores = {"sage": M.fit_sage(b.E, b.snaps, b.y, tr, va, VAL_DAYS + TEST_DAYS, seed),
                  "xgb_graph": M.fit_xgb(b.X, b.y, tr, va, seed, threads=a.threads)(b.X)}
        for name, s in scores.items():
            parts = {"validation": va, "test": b.masks["test"],
                     **{f"day {d}": day == d for d in VAL_DAYS + TEST_DAYS}}
            with open(a.out, "a") as f:
                for part, k in parts.items():
                    r = dict(part=part, seed=seed, model=name, n=int(k.sum()),
                             fraud_rate=float(b.y[k].mean()), **evaluate(b.y[k], s[k]))
                    f.write(json.dumps(r) + "\n")
                    print(r, flush=True)
