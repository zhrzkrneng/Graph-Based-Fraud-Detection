"""Run the experiments, appending one JSON line per result (finished runs are skipped).

  python -m scripts.run main      # all models, all labels, 5 seeds
  python -m scripts.run labels    # 10% and 1% of labels
  python -m scripts.run unseen    # one laundering pattern removed from training
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fraudgraph import models as M
from fraudgraph.data import TEST_DAYS, TRAIN_DAYS, VAL_DAYS, split_masks
from fraudgraph.features import standardise
from fraudgraph.graph import snapshots
from fraudgraph.metrics import evaluate

DAYS = TRAIN_DAYS + VAL_DAYS + TEST_DAYS


class Bench:
    def __init__(self, cache, out, threads):
        cache = Path(cache)
        self.df = pd.read_parquet(cache / "tx.parquet")
        F = pd.read_parquet(cache / "features.parquet")
        g = json.loads((cache / "groups.json").read_text())
        self.y, self.pattern = self.df["y"].to_numpy(), self.df["pattern"].to_numpy()
        self.masks = split_masks(self.df["day"])
        self.X = F.to_numpy(np.float32)
        self.n_tx, self.n_hist = len(g["tx"]), len(g["history"])
        self.Z = standardise(F, self.masks["train"])
        self.snaps = snapshots(self.df, F["amt_paid"].to_numpy(), DAYS, TRAIN_DAYS)
        self.E = M.Edges(self.df, self.Z, self.n_tx)
        self.out, self.threads, self._unsup = Path(out), threads, {}
        self._full = {}
        self.done = set()
        if self.out.exists():
            for line in self.out.read_text().splitlines():
                r = json.loads(line)
                self.done.add((r["exp"], r["setting"], r["seed"], r["model"]))

    def unsup(self, seed):
        """Label-free models depend only on the seed, so they are shared by all settings."""
        if seed not in self._unsup:
            tr = self.masks["train"]
            ae = M.ae_errors(self.Z, tr, seed)
            errs, emb = M.fit_gae(self.E, self.snaps, TRAIN_DAYS, seed)
            self._unsup = {seed: (ae, errs, emb)}
        return self._unsup[seed]

    def scores(self, name, tr, va, seed):
        X, tx, h, te = self.X, self.n_tx, self.n_hist, self.masks["test"]
        if name == "sage":
            return M.fit_sage(self.E, self.snaps, self.y, tr, va, TEST_DAYS, seed)[te]
        if name in ("ae", "gae"):
            ae, errs, _ = self.unsup(seed)
            return (ae if name == "ae" else M.combine(errs, self.masks["train"]))[te]
        if name == "xgb_tx":
            A = X[:, :tx]
        elif name == "xgb_history":
            A = X[:, :h]
        elif name == "xgb_graph":
            A = X
        else:
            ae, errs, emb = self.unsup(seed)
            A = np.column_stack([X, ae, errs] + ([emb] if name == "fusion" else []))
        return M.fit_xgb(A, self.y, tr, va, seed, threads=self.threads)(A[te])

    def run(self, exp, setting, seed, name, tr, va, pos=None):
        if (exp, setting, seed, name) in self.done:
            return
        t0, te = time.time(), self.masks["test"]
        if exp in ("main", "seen"):             # same fitted model, different test subset
            if (seed, name) not in self._full:
                self._full[seed, name] = self.scores(name, tr, va, seed)
            s = self._full[seed, name]
        else:
            s = self.scores(name, tr, va, seed)
        y = self.y[te]
        keep = np.ones(len(y), bool) if pos is None else (y == 0) | pos[te]
        r = dict(exp=exp, setting=setting, seed=seed, model=name,
                 n_pos_train=int(self.y[tr].sum()), n_pos_test=int(y[keep].sum()),
                 **evaluate(y[keep], s[keep]), seconds=round(time.time() - t0, 1))
        with self.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(r, flush=True)


SUPERVISED = ["xgb_tx", "xgb_history", "xgb_graph", "sage", "xgb_errors", "fusion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "labels", "unseen"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    b = Bench(a.cache, a.out, a.threads)
    tr, va = b.masks["train"], b.masks["val"]
    for seed in a.seeds:
        if a.exp == "main":
            for m in a.models or ["ae", "gae"] + SUPERVISED:
                b.run("main", "100%", seed, m, tr, va)
        elif a.exp == "labels":
            for frac in (0.1, 0.01):
                # A random share of transactions has been investigated; the rest have no
                # label and are left out. Validation labels are equally scarce.
                known = np.random.default_rng(seed).random(len(b.y)) < frac
                for m in a.models or SUPERVISED:
                    b.run("labels", f"{frac:.0%}", seed, m, tr & known, va & known)
        else:
            for p in sorted(set(b.pattern) - {"NONE"}):
                seen, pos = b.pattern != p, b.pattern == p
                for m in a.models or ["ae", "gae", "xgb_graph", "sage", "fusion"]:
                    b.run("unseen", p, seed, m, tr & seen, va & seen, pos)
                    if m not in ("ae", "gae"):       # same test, pattern seen in training
                        b.run("seen", p, seed, m, tr, va, pos)


if __name__ == "__main__":
    main()
