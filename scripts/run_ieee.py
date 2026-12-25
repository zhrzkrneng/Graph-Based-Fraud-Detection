"""Second data set (real payments). Usage: python -m scripts.run_ieee --data data/ieee"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fraudgraph import ieee
from fraudgraph.features import standardise
from fraudgraph.metrics import evaluate
from fraudgraph.models import ae_errors, fit_xgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ieee")
    ap.add_argument("--out", default="results/runs_ieee.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    df = ieee.load(a.data)
    y = df["isFraud"].to_numpy()
    m = ieee.split_masks(df["TransactionDT"])
    F, g = ieee.build(df)
    del df
    print({k: (int(v.sum()), int(y[v].sum())) for k, v in m.items()}, F.shape, flush=True)
    Z = standardise(F[g["graph"]], m["train"])
    col = {c: i for i, c in enumerate(F.columns)}
    A, te = F.to_numpy(np.float32), m["test"]
    sets = {"xgb_tx": g["tx"], "xgb_history": g["history"], "xgb_graph": g["graph"],
            "xgb_vendor": g["history"] + g["vendor"], "xgb_vendor_graph": g["graph"] + g["vendor"]}
    out = Path(a.out)
    done = {(r["setting"], r["seed"], r["model"]) for r in
            map(json.loads, out.read_text().splitlines())} if out.exists() else set()

    def save(setting, seed, name, fn, y_test=None):
        if (setting, seed, name) in done:
            return
        t0 = time.time()
        r = dict(exp="ieee", setting=setting, seed=seed, model=name, **evaluate(y[te] if y_test is None else y_test, fn()),
                 seconds=round(time.time() - t0, 1))
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(r, flush=True)

    for seed in a.seeds:
        err = ae_errors(Z, m["train"], seed)
        save("100%", seed, "ae", lambda: err[te])
        for frac in (1.0, 0.1, 0.01):
            known = np.random.default_rng(seed).random(len(y)) < frac
            tr, va = m["train"] & known, m["val"] & known
            for name in [*sets, "xgb_errors"]:
                def fit():
                    if name == "xgb_errors":
                        B = np.column_stack([A[:, [col[c] for c in g["graph"]]], err])
                    else:
                        B = A[:, [col[c] for c in sets[name]]]
                    return fit_xgb(B, y, tr, va, seed, threads=a.threads)(B[te])
                save(f"{frac:.0%}", seed, name, fit)
        # The same models under a random split of the same days and sizes. This is NOT a valid
        # estimate of future performance; it shows how much a random split overstates it.
        rows = np.flatnonzero(m["train"] | m["val"] | m["test"])
        rows = np.random.default_rng(seed).permutation(rows)
        cut = np.cumsum([m["train"].sum(), m["val"].sum()])
        r_tr, r_va, r_te = np.split(rows, cut)
        for name in ("xgb_tx", "xgb_history", "xgb_graph"):
            B = A[:, [col[c] for c in sets[name]]]
            save("random split", seed, name,
                 lambda: fit_xgb(B, y, r_tr, r_va, seed, threads=a.threads)(B[r_te]), y[r_te])


if __name__ == "__main__":
    main()
