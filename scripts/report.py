"""Summarise results/runs.jsonl as results/tables.md (mean and sd over seeds)."""
import pandas as pd

NAMES = {"ae": "Autoencoder (no labels)", "gae": "Graph autoencoder (no labels)",
         "xgb_tx": "XGBoost: transaction only", "xgb_history": "+ account history",
         "xgb_graph": "+ graph features", "sage": "GraphSAGE",
         "xgb_errors": "XGBoost graph + anomaly errors", "fusion": "Fusion: errors + embeddings"}


def table(df, metric, column):
    g = df.groupby(["model", column], sort=False)[metric].agg(["mean", "std", "size"])
    cell = g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}" if r["size"] > 1
                   else f"{r['mean']:.3f} (1 seed)", axis=1)
    t = cell.unstack(column)
    return t.reindex([m for m in NAMES if m in t.index]).rename(index=NAMES).fillna("")


if __name__ == "__main__":
    df = pd.read_json("results/runs.jsonl", lines=True)
    out = []
    for metric in ("pr_auc", "recall@1000"):
        out += [f"## {metric} by share of labels", "",
                table(df[df["exp"].isin(["main", "labels"])], metric, "setting").to_markdown(), ""]
        d = df[df["exp"].isin(["seen", "unseen"])]
        if len(d):
            d = d.groupby(["exp", "model", "seed"], as_index=False)[metric].mean()
            out += [f"## {metric} per pattern, averaged over the 8 patterns", "",
                    table(d, metric, "exp").to_markdown(), ""]
    open("results/tables.md", "w").write("\n".join(out))
    print("\n".join(out))
