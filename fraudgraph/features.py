"""Features for each transaction. Everything uses strictly earlier transactions only."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import TRAIN_DAYS


def past_sum(key, t, val):
    """Per row: sum of `val` over rows with the same key and a strictly smaller t.
    Also returns the time since the previous such row (nan if none)."""
    key, t = np.asarray(key), np.asarray(t)
    order = np.lexsort((t, key))
    k, tt, v = key[order], t[order], np.asarray(val, dtype=float)[order]
    n = len(k)
    idx = np.arange(n)
    new_group = np.r_[True, k[1:] != k[:-1]]
    new_block = new_group | np.r_[True, tt[1:] != tt[:-1]]
    group = np.maximum.accumulate(np.where(new_group, idx, 0))
    block = np.maximum.accumulate(np.where(new_block, idx, 0))
    before = np.cumsum(v) - v
    total = before[block] - before[group]
    gap = np.where(block > group, tt - tt[np.maximum(block - 1, 0)], np.nan)
    out, out_gap = np.empty(n), np.empty(n)
    out[order], out_gap[order] = total, gap
    return out, out_gap


def pagerank(src, dst, n, alpha=0.85, iters=50):
    """PageRank on the unweighted, de-duplicated directed graph, scaled to mean 1."""
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    A.data[:] = 1.0
    out = np.asarray(A.sum(1)).ravel()
    P = (sp.diags(np.divide(1.0, out, out=np.zeros(n), where=out > 0)) @ A).T.tocsr()
    p = np.full(n, 1.0 / n)
    for _ in range(iters):
        p = alpha * (P @ p + p[out == 0].sum() / n) + (1 - alpha) / n
    return p * n


def build(df):
    """Return (DataFrame of features, dict of nested feature groups)."""
    n = len(df)
    n_nodes = int(max(df["src"].max(), df["dst"].max())) + 1
    t, day = df["minute"].to_numpy(), df["day"].to_numpy()
    src, dst = df["src"].to_numpy(), df["dst"].to_numpy()
    train = np.isin(day, TRAIN_DAYS)
    X = {}

    # 1) the transaction itself. Amounts are centred per currency on training medians.
    for side in ("paid", "recv"):
        la = np.log1p(df[f"amt_{side}"].to_numpy())
        cur = df[f"cur_{side}"]
        med = pd.Series(la[train]).groupby(cur[train].to_numpy()).median()
        X[f"amt_{side}"] = la - cur.map(med).fillna(med.median()).to_numpy()
    X["same_currency"] = (df["cur_paid"] == df["cur_recv"]).to_numpy()
    X["same_bank"] = (df["from_bank"] == df["to_bank"]).to_numpy()
    X["self_transfer"] = src == dst
    X["hour"] = (t % 1440) / 60
    for col, prefix in (("format", "fmt"), ("cur_paid", "cur")):
        for v in sorted(df[col].unique()):
            X[f"{prefix}_{v.replace(' ', '_')}"] = (df[col] == v).to_numpy()
    tx = list(X)

    # Histories grow with time, so they are expressed as rates per elapsed day.
    elapsed = np.maximum(t, 1) / 1440
    amt = X["amt_paid"]
    for role, node in (("src", src), ("dst", dst)):
        # Activity of this account as payer ("out") and as payee ("in"): look up each
        # account's past in both roles by appending zero-valued query rows.
        for direction, other in (("out", src), ("in", dst)):
            keys, times = np.r_[other, node], np.r_[t, t]
            cnt, gap = past_sum(keys, times, np.r_[np.ones(n), np.zeros(n)])
            tot, _ = past_sum(keys, times, np.r_[amt, np.zeros(n)])
            cnt, tot = cnt[n:], tot[n:]
            X[f"{role}_{direction}_rate"] = np.log1p(cnt / elapsed)
            X[f"{role}_{direction}_mean_amt"] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        same = src if role == "src" else dst
        X[f"{role}_gap"] = np.log1p(past_sum(same, t, np.ones(n))[1])
    history = list(X)

    # 2) graph structure
    pair, rpair = src * n_nodes + dst, dst * n_nodes + src
    first = ~pd.Series(pair).duplicated().to_numpy()      # df is time-sorted
    for role, node in (("src", src), ("dst", dst)):
        for direction, other in (("out", src), ("in", dst)):
            deg = past_sum(np.r_[other, node], np.r_[t, t], np.r_[first, np.zeros(n)])[0][n:]
            X[f"{role}_{direction}_degree"] = np.log1p(deg / elapsed)
    X["pair_rate"] = np.log1p(past_sum(pair, t, np.ones(n))[0] / elapsed)
    rev = past_sum(np.r_[pair, rpair], np.r_[t, t], np.r_[np.ones(n), np.zeros(n)])[0][n:]
    X["reverse_pair_rate"] = np.log1p(rev / elapsed)
    pr_s, pr_d = np.ones(n), np.ones(n)
    for d in np.unique(day)[1:]:                           # snapshot of all earlier days
        past, now = day < d, day == d
        p = pagerank(src[past], dst[past], n_nodes)
        pr_s[now], pr_d[now] = p[src[now]], p[dst[now]]
    X["src_pagerank"], X["dst_pagerank"] = np.log(pr_s), np.log(pr_d)
    graph = list(X)

    F = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in X.items()})
    return F, {"tx": tx, "history": history, "graph": graph}


def standardise(F, train):
    """Dense matrix for the neural models, scaled with training statistics only."""
    A = F.to_numpy(np.float32)
    mu, sd = np.nanmean(A[train], 0, dtype=np.float64), np.nanstd(A[train], 0, dtype=np.float64)
    Z = (A - mu) / np.where(sd > 1e-6, sd, 1.0)
    return np.clip(np.nan_to_num(Z, nan=0.0), -5, 5).astype(np.float32)
