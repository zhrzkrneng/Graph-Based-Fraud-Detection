"""Which laundering does the currency rule catch: named patterns or the rest? Made after the
rule's scores were known, on the Small versions. Usage: python -m scripts.shortcut_patterns"""
import json

import polars as pl

from fraudgraph.data import load
from scripts.shortcut import add_history

if __name__ == "__main__":
    out = {}
    for name in ("HI-Small", "LI-Small"):
        d = load("data/ibm", last_day=99, name=name)
        d = add_history(pl.DataFrame({
            "minute": d["minute"].to_numpy(), "payer": d["src"].to_numpy(),
            "currency": d["cur_paid"].to_list(), "ach": (d["format"] == "ACH").to_numpy(),
            "pattern": d["pattern"].to_list(), "y": d["y"].to_numpy() == 1}))
        d = d.filter(pl.col("y") & pl.col("paid")).with_columns(
            kind=pl.when(pl.col("pattern") == "NONE").then(pl.lit("no pattern")).otherwise(pl.lit("named pattern")))
        g = d.group_by("kind").agg(
            payments=pl.len(), ach=pl.col("ach").mean(), new_currency=pl.col("new").mean(),
            caught_by_rule=(pl.col("ach") & pl.col("new")).sum()).sort("kind")
        out[name] = {r.pop("kind"): r for r in g.to_dicts()}
    json.dump(out, open("results/shortcut_patterns.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
