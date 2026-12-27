"""Group features: the neighbourhood two steps around both accounts of a transaction.

As in windows.py, every feature uses strictly earlier transactions only (minute resolution),
unless `ahead` is set: the offline model also follows transactions up to the same distance later.
Rows must be sorted by time.
"""
import numba as nb
import numpy as np
import pandas as pd

from .windows import _views, last_before

NEAR, FAR = 25, 10              # most recent transactions followed per side at step 1 and 2
MAX_EDGES = 4 * NEAR * (1 + 2 * FAR)
SHAPE = ["edges", "accounts", "pure_payers", "pure_payees", "through", "max_out", "max_in",
         "amount", "top_amount", "amount_sd", "same_amount", "span", "newest", "banks",
         "ach_share", "density"]
RISK = ["top", "second", "total", "high", "mean", "risky_amount"]
CHAIN = ["length", "risk"]
COMPONENT = ["edges", "risk", "accounts"]
N_SHAPE, N_RISK = len(SHAPE), len(RISK)
GROUPS = {"ach_4d": (True, 5760), "all_2d": (False, 2880)}


@nb.njit
def _follow(ptr, order, t, v, now, window, ach, only_ach, limit, out, size):
    """Append the latest transactions of v in [now - window, now) to out."""
    k, seen = last_before(ptr, order, t, v, now), 0
    while k >= ptr[v] and seen < limit:
        e = order[k]
        if t[e] < now - window:
            break
        if ach[e] or not only_ach:
            out[size] = e
            size += 1
        seen += 1
        k -= 1
    return size


@nb.njit
def _follow_ahead(ptr, order, t, v, i, window, ach, only_ach, limit, out, size):
    """Append the next transactions of v in [t[i], t[i] + window], without transaction i."""
    k, seen = last_before(ptr, order, t, v, t[i]) + 1, 0
    while k < ptr[v + 1] and seen < limit:
        e = order[k]
        if t[e] > t[i] + window:
            break
        if e != i and (ach[e] or not only_ach):
            out[size] = e
            size += 1
        seen += 1
        k += 1
    return size


@nb.njit
def _longest_run(a):
    best = run = 1
    for i in range(1, len(a)):
        run = run + 1 if a[i] == a[i - 1] else 1
        best = max(best, run)
    return best


@nb.njit
def _group(po, oo, pi, oi, src, dst, t, ach, only_ach, window, i, ahead, buf):
    """Distinct transactions within two steps of either account of transaction i."""
    now, n = t[i], 0
    for v in (src[i], dst[i]):
        n = _follow(po, oo, t, v, now, window, ach, only_ach, NEAR, buf, n)
        n = _follow(pi, oi, t, v, now, window, ach, only_ach, NEAR, buf, n)
        if ahead:
            n = _follow_ahead(po, oo, t, v, i, window, ach, only_ach, NEAR, buf, n)
            n = _follow_ahead(pi, oi, t, v, i, window, ach, only_ach, NEAR, buf, n)
    if n == 0:
        return buf[:0]
    ends = np.empty(2 * n, np.int64)
    for j in range(n):
        ends[2 * j], ends[2 * j + 1] = src[buf[j]], dst[buf[j]]
    for v in np.unique(ends):
        if v != src[i] and v != dst[i]:
            n = _follow(po, oo, t, v, now, window, ach, only_ach, FAR, buf, n)
            n = _follow(pi, oi, t, v, now, window, ach, only_ach, FAR, buf, n)
            if ahead:
                n = _follow_ahead(po, oo, t, v, i, window, ach, only_ach, FAR, buf, n)
                n = _follow_ahead(pi, oi, t, v, i, window, ach, only_ach, FAR, buf, n)
    return np.unique(buf[:n])


@nb.njit(parallel=True)
def _shape(po, oo, pi, oi, src, dst, t, ach, la, bank, ahead, only_ach, window):
    R = np.zeros((len(src), N_SHAPE), np.float32)
    for i in nb.prange(len(src)):
        E = _group(po, oo, pi, oi, src, dst, t, ach, only_ach, window, i, ahead,
                   np.empty(MAX_EDGES * 4, np.int64))
        m = len(E)
        if m == 0:
            continue
        a, b = np.sort(src[E]), np.sort(dst[E])
        ua, ub = np.unique(a), np.unique(b)
        both, j = 0, 0
        for x in ua:
            while j < len(ub) and ub[j] < x:
                j += 1
            both += j < len(ub) and ub[j] == x
        x, nodes = la[E], len(ua) + len(ub) - both
        R[i] = np.array([m, nodes, len(ua) - both, len(ub) - both, both, _longest_run(a),
                         _longest_run(b), np.log(np.exp(x).sum()), x.max(), x.std(),
                         (np.abs(x - la[i]) < 0.02).sum(), t[E].max() - t[E].min(),
                         t[i] - t[E].max(), len(np.unique(bank[E])), ach[E].sum() / m, m / nodes],
                        np.float32)
    return R


@nb.njit(parallel=True)
def _group_risk(po, oo, pi, oi, src, dst, t, ach, la, score, ahead, only_ach, window):
    R = np.zeros((len(src), N_RISK), np.float32)
    for i in nb.prange(len(src)):
        E = _group(po, oo, pi, oi, src, dst, t, ach, only_ach, window, i, ahead,
                   np.empty(MAX_EDGES * 4, np.int64))
        top = second = total = high = money = 0.0
        for e in E:
            x = score[e]
            total += x
            high += x > 0.3
            money += x * np.exp(la[e])
            if x > top:
                top, second = x, top
            elif x > second:
                second = x
        if len(E):
            R[i] = np.array([top, second, total, high, total / len(E), np.log1p(money)], np.float32)
    return R


@nb.njit
def _chain(pi, oi, src, t, ach, score, window):
    """Money trail ending in each transaction: the longest chain of transfers that could have
    fed the payer, and the discounted risk collected along the riskiest one."""
    n = len(src)
    length, risk = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i in range(n):
        k, seen = last_before(pi, oi, t, src[i], t[i]), 0
        while k >= pi[src[i]] and seen < 50:
            e = oi[k]
            if t[e] < t[i] - window:
                break
            if ach[e] == ach[i]:
                length[i] = max(length[i], length[e] + 1)
                risk[i] = max(risk[i], score[e] + 0.7 * risk[e])
            seen += 1
            k -= 1
    return length, risk


@nb.njit
def _root(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@nb.njit
def _components(src, dst, t, score, cut, n_nodes):
    """Connected groups that grow with every transaction whose risk is above `cut`; a
    transaction sees the groups of its two accounts as they were before its minute."""
    parent = np.arange(n_nodes)
    edges, risk, size = np.zeros(n_nodes), np.zeros(n_nodes), np.ones(n_nodes)
    n, i = len(src), 0
    R = np.zeros((n, 7), np.float32)
    while i < n:
        j = i
        while j < n and t[j] == t[i]:
            a, b = _root(parent, src[j]), _root(parent, dst[j])
            R[j] = np.array([edges[a], risk[a], size[a], edges[b], risk[b], size[b],
                             (a == b) and src[j] != dst[j]], np.float32)
            j += 1
        for k in range(i, j):
            if score[k] > cut:
                a, b = _root(parent, src[k]), _root(parent, dst[k])
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    edges[a] += edges[b]
                    risk[a] += risk[b]
                edges[a] += 1
                risk[a] += score[k]
        i = j
    return R


def _amounts(df, train):
    """Log amount relative to the typical training amount of its currency."""
    la = np.log(np.maximum(df["amt_paid"].to_numpy(), 0.01))
    med = pd.Series(la[train]).groupby(df["cur_paid"].to_numpy()[train]).median()
    return la - df["cur_paid"].map(med).fillna(med.median()).to_numpy(dtype=float)


def group_features(df, train, ahead=False):
    """Size, shape, money and timing of the group around each transaction."""
    src, dst, t, out, inn = _views(df)
    ach, la = (df["format"] == "ACH").to_numpy(), _amounts(df, train)
    bank = df["from_bank"].to_numpy()
    R = [_shape(*out, *inn, src, dst, t, ach, la, bank, ahead, *g) for g in GROUPS.values()]
    return np.hstack(R), [f"group_{g}_{s}" for g in GROUPS for s in SHAPE]


def group_risk_features(df, train, score, ahead=False):
    """First-stage risk inside the group, along the money trail and in growing risky groups."""
    src, dst, t, out, inn = _views(df)
    ach, la = (df["format"] == "ACH").to_numpy(), _amounts(df, train)
    score = np.asarray(score, np.float32)
    R = [_group_risk(*out, *inn, src, dst, t, ach, la, score, ahead, *g) for g in GROUPS.values()]
    names = [f"group_{g}_risk_{s}" for g in GROUPS for s in RISK]
    if ahead:
        return np.hstack(R), names
    R.append(np.column_stack(_chain(*inn, src, t, ach, score, 2880)))
    names += [f"trail_{s}" for s in CHAIN]
    for cut in (0.1, 0.4):
        R.append(_components(src, dst, t, score, cut, len(out[0]) - 1))
        names += [f"component_{cut}_{r}_{s}" for r in ("src", "dst") for s in COMPONENT]
        names.append(f"component_{cut}_joined")
    return np.hstack(R), names
