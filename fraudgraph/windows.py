"""Windowed neighbourhood, flow-pattern and risk-propagation features for transactions.

Rows must be sorted by time. Every feature of a transaction uses strictly earlier
transactions only (minute resolution), so nothing depends on where the data is split.
"""
import numba as nb
import numpy as np
import pandas as pd

from .features import past_sum

CAP = 400                       # most recent events read per account
FAN = 60                        # most neighbours kept per side in the pattern search
WINDOWS = {"6h": 360, "1d": 1440, "2d": 2880, "all": 1 << 40}
STATS = ["n", "sum", "max", "partners", "ach_n", "ach_sum", "ach_partners", "same_amount",
         "ach_same_amount", "gap", "ach_gap", "sd", "same_currency", "banks"]
PATTERN = ["payers_of_payee", "payees_of_payer", "second_payers", "payers_of_payer",
           "payees_of_payee", "second_payees", "shared_origin", "shared_origin_max",
           "shared_target", "shared_target_max", "bipartite", "cycle"]
N_STATS, N_PATTERN = len(STATS), len(PATTERN)      # numba needs plain integers


@nb.njit
def index(key, n):
    """Row numbers grouped by key: rows of key k are order[ptr[k]:ptr[k + 1]], in time order."""
    ptr = np.zeros(n + 1, np.int64)
    for k in key:
        ptr[k + 1] += 1
    ptr = np.cumsum(ptr)
    order, at = np.empty(len(key), np.int64), ptr.copy()
    for i in range(len(key)):
        order[at[key[i]]] = i
        at[key[i]] += 1
    return ptr, order


@nb.njit
def last_before(ptr, order, t, v, when):
    """Position of the latest event of account v strictly before `when`."""
    a, b = ptr[v], ptr[v + 1]
    while a < b:
        m = (a + b) // 2
        if t[order[m]] < when:
            a = m + 1
        else:
            b = m
    return a - 1


@nb.njit
def _distinct(a, m):
    return len(np.unique(a[:m]))


@nb.njit(parallel=True)
def _scan(ptr, order, node, t, other, bank, la, ach, cur, windows):
    k = N_STATS
    R = np.full((len(node), k * len(windows)), np.nan, np.float32)
    for i in nb.prange(len(node)):
        who, who_ach, bk = np.empty(CAP, np.int64), np.empty(CAP, np.int64), np.empty(CAP, np.int64)
        n = n_ach = same = same_ach = same_cur = 0
        s = s_ach = l1 = l2 = 0.0
        top = gap = gap_ach = np.nan
        pos, w = last_before(ptr, order, t, node[i], t[i]), 0
        while True:
            stop = pos < ptr[node[i]] or n >= CAP
            e = -1 if stop else order[pos]
            dt = (1 << 60) if stop else t[i] - t[e]
            while w < len(windows) and dt > windows[w]:
                sd = np.sqrt(max(l2 / n - (l1 / n) ** 2, 0.0)) if n else np.nan
                R[i, w * k:(w + 1) * k] = np.array([
                    n, np.log1p(s), top, _distinct(who, n), n_ach, np.log1p(s_ach),
                    _distinct(who_ach, n_ach), same, same_ach, gap, gap_ach, sd, same_cur,
                    _distinct(bk, n)], np.float32)
                w += 1
            if stop or w >= len(windows):
                break
            x = la[e]
            who[n], bk[n] = other[e], bank[e]
            if n == 0:
                gap = dt
            if not top >= x:
                top = x
            n += 1
            s += np.exp(x)
            l1 += x
            l2 += x * x
            same_cur += cur[e] == cur[i]
            match = abs(x - la[i]) < 0.02
            same += match
            if ach[e]:
                if n_ach == 0:
                    gap_ach = dt
                who_ach[n_ach] = other[e]
                n_ach += 1
                s_ach += np.exp(x)
                same_ach += match
            pos -= 1
    return R


@nb.njit
def _near(ptr, order, t, v, now, window, ach, kind, other, ban1, ban2, limit, out, size):
    """Append partners of v in same-class transactions of [now - window, now)."""
    k, seen, start = last_before(ptr, order, t, v, now), 0, size
    while k >= ptr[v] and seen < limit and size < len(out):
        e = order[k]
        if t[e] < now - window:
            break
        if ach[e] == kind and other[e] != ban1 and other[e] != ban2:
            out[size] = other[e]
            size += 1
        seen += 1
        k -= 1
    return size


@nb.njit
def _overlap(a, na, b, nb_):
    """How many entries of a occur in b, and the largest number of times one does."""
    found = best = 0
    for i in range(na):
        m = 0
        for j in range(nb_):
            m += a[i] == b[j]
        found += m > 0
        best = max(best, m)
    return found, best


@nb.njit(parallel=True)
def _patterns(po, oo, pi, oi, src, dst, t, ach, window, ahead):
    """Fan, scatter-gather, bipartite and cycle counts around each transaction u -> v."""
    R = np.zeros((len(src), N_PATTERN), np.float32)
    for i in nb.prange(len(src)):
        u, v, now, c = src[i], dst[i], t[i] + ahead, ach[i]
        A, B, U, V = (np.empty(FAN, np.int64), np.empty(FAN, np.int64),
                      np.empty(FAN, np.int64), np.empty(FAN, np.int64))
        P, Q, Y = np.empty(8 * FAN, np.int64), np.empty(8 * FAN, np.int64), np.empty(20, np.int64)
        na = _near(pi, oi, t, v, now, window, ach, c, src, u, v, CAP, A, 0)
        nb_ = _near(po, oo, t, u, now, window, ach, c, dst, u, v, CAP, B, 0)
        nu = _near(pi, oi, t, u, now, window, ach, c, src, u, u, CAP, U, 0)
        nv = _near(po, oo, t, v, now, window, ach, c, dst, v, v, CAP, V, 0)
        np_ = nq = bip = cyc = 0
        for j in range(na):
            np_ = _near(pi, oi, t, A[j], now, window, ach, c, src, A[j], A[j], 8, P, np_)
        for j in range(nb_):
            nq = _near(po, oo, t, B[j], now, window, ach, c, dst, B[j], B[j], 8, Q, nq)
        for j in range(na):
            ny = _near(po, oo, t, A[j], now, window, ach, c, dst, A[j], A[j], 20, Y, 0)
            bip += _overlap(Y, ny, B, nb_)[0] > 0
        for j in range(nv):
            cyc += 2 * (V[j] == u)
        cyc += _overlap(V, nv, U, nu)[0]
        origin, target = _overlap(U, nu, P, np_), _overlap(V, nv, Q, nq)
        R[i] = np.array([na, nb_, np_, nu, nv, nq, origin[0], origin[1], target[0], target[1],
                         bip, cyc], np.float32)
    return R


@nb.njit(parallel=True)
def _risk(ptr, order, node, t, score, window):
    R = np.zeros((len(node), 5), np.float32)
    for i in nb.prange(len(node)):
        k, n, high = last_before(ptr, order, t, node[i], t[i]), 0, 0
        top = second = total = 0.0
        while k >= ptr[node[i]] and n < CAP:
            e = order[k]
            if t[e] < t[i] - window:
                break
            x = score[e]
            total += x
            high += x > 0.3
            if x > top:
                top, second = x, top
            elif x > second:
                second = x
            n += 1
            k -= 1
        R[i] = np.array([top, total, high, second, total / n if n else 0.0], np.float32)
    return R


def _views(df):
    src, dst = df["src"].to_numpy(), df["dst"].to_numpy()
    n = int(max(src.max(), dst.max())) + 1
    return src, dst, df["minute"].to_numpy(), index(src, n), index(dst, n)


def window_blocks(df, train):
    """Yield the window features in four blocks, to keep memory use low on large data."""
    src, dst, t, out, inn = _views(df)
    la = np.log(np.maximum(df["amt_paid"].to_numpy(), 0.01))
    med = pd.Series(la[train]).groupby(df["cur_paid"].to_numpy()[train]).median()
    la = la - df["cur_paid"].map(med).fillna(med.median()).to_numpy(dtype=float)
    ach, cur = (df["format"] == "ACH").to_numpy(), pd.factorize(df["cur_paid"])[0]
    to_bank, from_bank = df["to_bank"].to_numpy(), df["from_bank"].to_numpy()
    w = np.array(list(WINDOWS.values()))
    for role, node in (("src", src), ("dst", dst)):
        for d, (ptr, order), other, bank in (("out", out, dst, to_bank), ("in", inn, src, from_bank)):
            yield (_scan(ptr, order, node, t, other, bank, la, ach, cur, w),
                   [f"{role}_{d}_{k}_{s}" for k in WINDOWS for s in STATS])


def window_features(df, train):
    """Activity of payer and payee, as payer and as payee, in four look-back windows."""
    parts, names = zip(*window_blocks(df, train))
    return np.hstack(parts), sum(names, [])


def pattern_features(df, windows=(1440, 5760), ahead=0):
    """Flow patterns in the look-back windows; the offline model sets `ahead` to shift the end of
    the window that many minutes past the transaction."""
    src, dst, t, out, inn = _views(df)
    ach = (df["format"] == "ACH").to_numpy()
    R = [_patterns(*out, *inn, src, dst, t, ach, w, ahead) for w in windows]
    return np.hstack(R), [f"{p}_{w // 1440}d" for w in windows for p in PATTERN]


def raw_features(df):
    """Uncentred amounts, bank and category codes, account age, habits per payment format."""
    src, dst, t = (df[c].to_numpy() for c in ("src", "dst", "minute"))
    amt, X = df["amt_paid"], {}
    X["log_amount"], X["cents"] = np.log1p(amt), (amt * 100).round() % 100
    X["round_amount"] = (amt % 10) == 0
    X["received_ratio"] = np.log1p(df["amt_recv"]) - np.log1p(amt)
    for c in ("cur_paid", "cur_recv", "format"):
        X[c] = pd.factorize(df[c], sort=True)[0]
    X["from_bank"], X["to_bank"] = df["from_bank"], df["to_bank"]
    first = pd.Series(np.r_[t, t]).groupby(np.r_[src, dst]).min()
    one = np.ones(len(df))
    for role, node in (("src", src), ("dst", dst)):
        X[f"{role}_age"] = t - first.reindex(node).to_numpy()
        X[f"{role}_format_n"], X[f"{role}_format_gap"] = past_sum(node * 8 + X["format"], t, one)
        X[f"{role}_currency_n"] = past_sum(node * 20 + X["cur_paid"], t, one)[0]
    return np.column_stack([np.asarray(v, np.float32) for v in X.values()]), list(X)


def risk_features(df, score, windows=(1440, 1 << 40)):
    """Highest, total and mean first-stage score of each account's earlier transactions."""
    src, dst, t, out, inn = _views(df)
    score = np.asarray(score, np.float32)
    return np.hstack([_risk(*g, node, t, score, w) for w in windows
                      for node in (src, dst) for g in (out, inn)])
