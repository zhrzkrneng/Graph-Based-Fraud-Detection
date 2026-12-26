"""One rule, no learning: flag an ACH payment when the payer has paid before, but never in
this currency. It exposes a probable simulator shortcut in IBM AML HI-Small.
Usage: python -m scripts.currency_rule      # after scripts.benchmark's split, 60/20/20
"""
import json

import numpy as np
import pandas as pd

from fraudgraph.data import LAST_DAY, load
from fraudgraph.features import past_sum

if __name__ == "__main__":
    df = load("data/ibm", last_day=99)
    n, y, t, payer = len(df), df["y"].to_numpy(), df["minute"].to_numpy(), df["src"].to_numpy()
    currency, i = pd.factorize(df["cur_paid"])[0], np.arange(len(df))
    paid = past_sum(payer, t, np.ones(n))[0]
    paid_same = past_sum(payer * 20 + currency, t, np.ones(n))[0]
    flag = (df["format"] == "ACH").to_numpy() & (paid > 0) & (paid_same == 0)
    test, out = i >= int(0.8 * n), {}
    for part, m in {"train": i < int(0.6 * n), "validation": (i >= int(0.6 * n)) & ~test, "test": test,
                    "test, without days after the 10th": test & (df["day"] <= LAST_DAY).to_numpy()}.items():
        tp = int((flag & m & (y == 1)).sum())
        out[part] = dict(flagged=int((flag & m).sum()), laundering=int(y[m].sum()), hits=tp,
                         precision=tp / int((flag & m).sum()), recall=tp / int(y[m].sum()),
                         f1=2 * tp / int((flag & m).sum() + y[m].sum()))
    json.dump(out, open("results/currency_rule.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
