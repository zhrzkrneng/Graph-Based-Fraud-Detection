"""Does the currency shortcut of IBM AML hold on every version of the data, and where does it come from?

The rule was found on HI-Small and is fixed: flag an ACH payment when the payer has paid before,
but never in this currency. Nothing is fitted or tuned here. The other rules are controls that
each drop one ingredient. Rows are ordered by time and split 60/20/20 as in the AML paper.
"Before" means a strictly earlier minute.

The "tail" is the set of days after ordinary activity has stopped: the days after the last one
that has at least 10% of the median number of transactions per day.

Usage: python -m scripts.shortcut HI-Small LI-Small HI-Medium LI-Medium
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

COLS = ["ts", "from_bank", "from_acc", "to_bank", "to_acc", "amt_recv", "cur_recv",
        "amt_paid", "cur_paid", "format", "y"]
N_BOOT = 1000


def read(path):
    """Unique rows in time order, with only the columns the rules need."""
    d = pl.scan_csv(path, has_header=True, new_columns=COLS, schema_overrides=[pl.String] * 11)
    d = d.with_columns(row=pl.struct(pl.all()).hash()).with_row_index("i")
    d = d.select("i", "row", payer=pl.concat_str("from_bank", "from_acc", separator="_").hash(),
                 currency=pl.col("cur_paid").cast(pl.Categorical).to_physical(),
                 ach=pl.col("format") == "ACH", exchange=pl.col("cur_paid") != pl.col("cur_recv"),
                 minute=pl.col("ts").str.to_datetime("%Y/%m/%d %H:%M"), y=pl.col("y") == "1")
    d = d.collect(engine="streaming").unique("row", keep="first").drop("row")
    return d.sort("minute", "i").with_columns(day=pl.col("minute").dt.date())


def add_history(d):
    """paid: the payer has paid before; new: never in this currency (strictly earlier minutes)."""
    return d.with_columns(
        paid=pl.col("minute") > pl.col("minute").min().over("payer"),
        new=pl.col("minute") == pl.col("minute").min().over("payer", "currency"))


def last_ordinary_day(d):
    n = d.group_by("day").len().sort("day")
    return n.filter(pl.col("len") >= 0.1 * n["len"].median())["day"].max()


RULES = {"ACH, paid before, new currency": pl.col("ach") & pl.col("paid") & pl.col("new"),
         "ACH": pl.col("ach"),
         "ACH, paid before": pl.col("ach") & pl.col("paid"),
         "ACH, paid before, known currency": pl.col("ach") & pl.col("paid") & ~pl.col("new"),
         "not ACH, paid before, new currency": ~pl.col("ach") & pl.col("paid") & pl.col("new")}


def score(flagged, laundering, hits):
    return dict(flagged=int(flagged), laundering=int(laundering), hits=int(hits),
                precision=float(hits / max(flagged, 1)), recall=float(hits / max(laundering, 1)),
                f1=float(2 * hits / max(flagged + laundering, 1)))


def interval(d, flag):
    """95% interval of precision and F1, resampling payers rather than single transactions."""
    c = (d.with_columns(f=flag).filter(pl.col("f") | pl.col("y")).group_by("payer")
         .agg(f=pl.col("f").sum(), y=pl.col("y").sum(), h=(pl.col("f") & pl.col("y")).sum()))
    a, rng = c.select("f", "y", "h").to_numpy().astype(float), np.random.default_rng(0)
    s = np.array([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(N_BOOT)])
    return dict(precision_95=np.quantile(s[:, 2] / s[:, 0], [.025, .975]).tolist(),
                f1_95=np.quantile(2 * s[:, 2] / (s[:, 0] + s[:, 1]), [.025, .975]).tolist())


def cause(d):
    """How regular are the currencies of ordinary and of laundering payments?"""
    old = d.filter(pl.col("paid"))
    out = {}
    for name, m in (("ordinary", ~pl.col("y")), ("laundering", pl.col("y"))):
        e = old.filter(m)
        out[name] = {"payments": len(e), "new currency": e["new"].mean(),
                     "ACH": e["ach"].mean(), "currency exchange": e["exchange"].mean(),
                     "new currency among ACH": e.filter("ach")["new"].mean(),
                     "new currency among the rest": e.filter(~pl.col("ach"))["new"].mean()}
    per = d.filter(~pl.col("y")).group_by("payer").agg(
        n=pl.len(), all=pl.col("currency").n_unique(),
        ach_n=pl.col("ach").sum(), ach=pl.col("currency").filter(pl.col("ach")).n_unique())
    out["payers with one currency, ordinary payments, two or more"] = (
        per.filter(pl.col("n") > 1)["all"] == 1).mean()
    out["payers with one currency, ordinary ACH payments, two or more"] = (
        per.filter(pl.col("ach_n") > 1)["ach"] == 1).mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--data", default="data/ibm")
    ap.add_argument("--out", default="results/shortcut.json")
    args = ap.parse_args()
    path = Path(args.out)
    res = json.loads(path.read_text()) if path.exists() else {}
    for name in args.names:
        d = add_history(read(f"{args.data}/{name}_Trans.csv")).with_row_index("k")
        n, last = len(d), last_ordinary_day(d)
        k, test = pl.col("k"), pl.col("k") >= int(0.8 * n)
        parts = {"train": k < int(0.6 * n), "validation": (k >= int(0.6 * n)) & ~test,
                 "test": test, "test, without the tail": test & (pl.col("day") <= last)}
        r = dict(rows=n, laundering=int(d["y"].sum()), last_ordinary_day=str(last), rules={})
        for rule, flag in RULES.items():
            r["rules"][rule] = {}
            for part, m in parts.items():
                e = d.filter(m)
                f = e.select(flag.alias("f"))["f"]
                r["rules"][rule][part] = score(f.sum(), e["y"].sum(), (f & e["y"]).sum())
                if rule == "ACH, paid before, new currency":
                    r["rules"][rule][part] |= interval(e, flag)
        r["cause"] = cause(d.filter(pl.col("day") <= last))
        res[name] = r
        path.write_text(json.dumps(res, indent=1))
        print(name, json.dumps(r, indent=1), flush=True)


if __name__ == "__main__":
    main()
