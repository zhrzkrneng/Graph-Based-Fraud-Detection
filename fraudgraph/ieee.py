"""IEEE-CIS: real card payments without an account id. The graph links an approximate
account to the card, address, e-mail and device values it shares with other accounts."""
from pathlib import Path

import numpy as np
import pandas as pd

from .features import past_sum

DAY = 86400
SPLIT = {"train": (31, 120), "val": (121, 150), "test": (151, 183)}   # days 1-30: history only
ATTRS = ["card1", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo"]
CATS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]


def load(data_dir):
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "train_transaction.csv")
    ident = pd.read_csv(data_dir / "train_identity.csv", usecols=["TransactionID", "DeviceInfo"])
    df = df.merge(ident, on="TransactionID", how="left")
    return df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)


def split_masks(t):
    day = np.asarray(t) // DAY
    return {k: (day >= a) & (day <= b) for k, (a, b) in SPLIT.items()}


def account_proxy(df):
    """card1 + addr1 + day the card was first seen (transaction day minus D1).
    A missing part is a value of its own: left as NaN it would turn the whole key into NaN
    and merge every incomplete row into one giant account."""
    start = np.floor(df["TransactionDT"] / DAY) - df["D1"]
    key = pd.DataFrame({"card": df["card1"], "addr": df["addr1"], "start": start})
    return key.groupby(["card", "addr", "start"], dropna=False, sort=False).ngroup().to_numpy()


def build(df):
    n, t = len(df), df["TransactionDT"].to_numpy()
    train = split_masks(t)["train"]
    elapsed = np.maximum(t / DAY, 1.0)
    rate = lambda x: np.log1p(x / elapsed)
    X = {}

    X["amount"] = np.log1p(df["TransactionAmt"])
    X["cents"] = df["TransactionAmt"] % 1
    X["hour"] = (t % DAY) / 3600
    for c in ("card2", "card3", "card5", "addr2", "dist1"):
        X[c] = df[c]
    X["has_device"] = df["DeviceInfo"].notna()
    for c in CATS:                                    # frequent training values only
        for v in df.loc[train, c].value_counts().index[:10]:
            X[f"{c}_{v}".replace(" ", "_")] = df[c] == v
    tx = list(X)

    acc, amt = account_proxy(df), np.log1p(df["TransactionAmt"].to_numpy())
    cnt, gap = past_sum(acc, t, np.ones(n))
    tot, _ = past_sum(acc, t, amt)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    X["acc_count"], X["acc_rate"], X["acc_gap"] = np.log1p(cnt), rate(cnt), np.log1p(gap)
    X["acc_mean_amt"], X["acc_amt_change"] = mean, amt - mean
    history = list(X)

    for c in ATTRS:
        known = df[c].notna().to_numpy()
        a = pd.factorize(df[c])[0]
        pair = np.where(known, acc.astype(np.int64) * (a.max() + 2) + a, -1)
        first = ~pd.Series(pair).duplicated().to_numpy()
        blank = lambda v: np.where(known, v, np.nan)
        X[f"{c}_tx"] = blank(rate(past_sum(a, t, np.ones(n))[0]))
        X[f"{c}_accounts"] = blank(rate(past_sum(a, t, first)[0]))       # degree of the value
        if c not in ("card1", "addr1"):                                  # fixed per account
            X[f"{c}_acc_degree"] = np.log1p(past_sum(acc, t, first & known)[0])
            X[f"{c}_seen"] = blank(np.log1p(past_sum(pair, t, np.ones(n))[0]))
    graph = list(X)

    # Columns engineered by the payment company; some already count linked cards/addresses.
    vendor = [c for c in df.columns if c[0] in "CDV" and c[1:].isdigit()]
    for c in vendor:
        X[c] = df[c]
    for c in [f"M{i}" for i in range(1, 10)]:
        X[c] = df[c].map({"F": 0, "T": 1, "M0": 0, "M1": 1, "M2": 2})
        vendor.append(c)
    F = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in X.items()})
    return F, {"tx": tx, "history": history, "graph": graph, "vendor": vendor}


def grouped_split(groups, sizes, seed):
    """Random split in which every group (account) lies entirely in one part.
    `sizes` are the target row counts; returns row positions for each part."""
    groups = np.asarray(groups)
    ids, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(ids))
    end = np.empty(len(ids), dtype=np.int64)
    end[order] = np.cumsum(count[order])
    part = np.searchsorted(np.cumsum(sizes)[:-1], end, side="left")
    return [np.flatnonzero(part[inv] == k) for k in range(len(sizes))]
