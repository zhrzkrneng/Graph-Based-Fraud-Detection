"""Which laundering transactions does the two-stage model miss? Validation days only.

Uses the predictions kept by scripts.extensions and writes results/missed.json: recall for
transactions with and without a named pattern, by how many earlier laundering transactions the
two accounts already had, and the F1 of a model that caught every pattern transaction, none of
the others, and raised no false alarm.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.benchmark import best_threshold

BINS, LABELS = [-1, 0, 1, 3, np.inf], ["0", "1", "2-3", "4+"]


def earlier_laundering(d):
    """Earlier laundering transactions of either account, for each laundering row."""
    pos = d[d["y"] == 1]
    ends = pd.DataFrame({"node": np.r_[pos["src"], pos["dst"]], "t": np.r_[pos["minute"], pos["minute"]]})
    times = {k: np.sort(g.to_numpy()) for k, g in ends.groupby("node")["t"]}
    return pd.Series([sum(int(np.searchsorted(times[v], t)) for v in {u, w})
                      for u, w, t in zip(pos["src"], pos["dst"], pos["minute"])], index=pos.index)


def main(seeds=(0, 1, 2)):
    d = pd.read_parquet("cache/benchmark/rows.parquet")
    a, b = int(0.6 * len(d)), int(0.8 * len(d))
    d = d.iloc[:b]
    v = d.iloc[a:].copy()
    y = v["y"].to_numpy()
    hits = []
    for seed in seeds:
        s = np.load(f"cache/extensions/risk_{seed}.npy")
        hits.append(s >= best_threshold(y, s))
    v["found"] = np.mean(hits, axis=0)
    p = v[v["y"] == 1].copy()
    p["earlier"] = pd.cut(earlier_laundering(d).reindex(p.index), BINS, labels=LABELS)
    named = p["pattern"] != "NONE"

    def stats(g):
        return dict(n=len(g), recall=round(float(g["found"].mean()), 3))

    share = named.mean()
    out = {"laundering": len(p), "named pattern": stats(p[named]), "no pattern": stats(p[~named]),
           "named pattern, by earlier laundering of the accounts":
               {k: stats(g) for k, g in p[named].groupby("earlier", observed=True)},
           "f1 if exactly the pattern transactions were found": round(float(2 * share / (1 + share)), 3)}
    Path("results/missed.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
