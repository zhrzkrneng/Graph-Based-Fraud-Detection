import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import average_precision_score

from .graph import SparseMean


def fit_xgb(X, y, tr, va, seed, rounds=400, threads=4):
    """Gradient boosting with early stopping on validation PR-AUC. Returns a scorer."""
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                  max_depth=6, eta=0.1, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, seed=seed, nthread=threads)
    dtr = xgb.QuantileDMatrix(X[tr], y[tr], nthread=threads)
    dva = xgb.QuantileDMatrix(X[va], y[va], ref=dtr, nthread=threads)
    b = xgb.train(params, dtr, rounds, evals=[(dva, "val")], early_stopping_rounds=40,
                  verbose_eval=False)
    return lambda Z: b.inplace_predict(Z, iteration_range=(0, b.best_iteration + 1))


# ---------------------------------------------------------------- tabular autoencoder
def ae_errors(Z, train, seed, epochs=4, batch=8192):
    """Autoencoder on transaction features. No labels are used, so the ~0.1% laundering
    in the training days stays in as contamination, as it would in practice."""
    torch.manual_seed(seed)
    d = Z.shape[1]
    net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 8), nn.ReLU(),
                        nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, d))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    T, idx = torch.from_numpy(Z), torch.from_numpy(np.flatnonzero(train))
    for _ in range(epochs):
        for b in idx[torch.randperm(len(idx))].split(batch):
            loss = F.mse_loss(net(T[b]), T[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.cat([((net(b) - b) ** 2).mean(1) for b in T.split(200_000)]).numpy()


# ---------------------------------------------------------------- graph models
class SAGE(nn.Module):
    """GraphSAGE with mean aggregation, separately over payees and payers."""
    def __init__(self, d_in, hidden=32, d_out=16):
        super().__init__()
        dims = [d_in, hidden, d_out]
        self.layers = nn.ModuleList(
            nn.ModuleList(nn.Linear(a, b) for _ in range(3)) for a, b in zip(dims, dims[1:]))

    def forward(self, snap):
        h = snap.x
        for i, (own, out, inc) in enumerate(self.layers):
            m_out, m_in = (SparseMean.apply(M, Mt, h) for M, Mt in snap.ops)
            h = own(h) + out(m_out) + inc(m_in)
            if i == 0:
                h = F.relu(h)
        return h


def mlp(d, out, hidden=64):
    return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Edges:
    """Tensors shared by the graph models."""
    def __init__(self, df, Z, n_tx):
        self.src = torch.from_numpy(df["src"].to_numpy())
        self.dst = torch.from_numpy(df["dst"].to_numpy())
        self.day = df["day"].to_numpy()
        self.Z, self.n_tx = torch.from_numpy(Z), n_tx

    def rows(self, d, mask=None):
        m = self.day == d
        return torch.from_numpy(np.flatnonzero(m if mask is None else m & mask))


def fit_sage(E, snaps, y, tr, va, score_days, seed, epochs=100, lr=1e-2, hidden=64,
             neg_keep=0.1, log=None):
    """Supervised transaction classifier on [payer embedding, payee embedding, features]."""
    torch.manual_seed(seed)
    enc = SAGE(next(iter(snaps.values())).x.shape[1], hidden)
    head = mlp(32 + E.Z.shape[1], 1, 2 * hidden)
    params = [*enc.parameters(), *head.parameters()]
    opt = torch.optim.Adam(params, lr, weight_decay=1e-5)
    Y = torch.from_numpy(y.astype(np.float32))
    logit = lambda z, r: head(torch.cat([z[E.src[r]], z[E.dst[r]], E.Z[r]], 1)).squeeze(1)
    tr_rows = {d: E.rows(d, tr) for d in snaps}
    tr_rows = {d: r for d, r in tr_rows.items() if len(r)}
    va_rows = {d: E.rows(d, va) for d in snaps}
    va_rows = {d: r for d, r in va_rows.items() if len(r)}

    def score(rows):
        with torch.no_grad():
            return {d: logit(enc(snaps[d]), r).numpy() for d, r in rows.items()}

    best, state = -1.0, None
    for ep in range(epochs):
        for d in np.random.default_rng(seed * 1000 + ep).permutation(list(tr_rows)):
            r = tr_rows[int(d)]
            r = r[(Y[r] == 1) | (torch.rand(len(r)) < neg_keep)]
            loss = F.binary_cross_entropy_with_logits(logit(enc(snaps[int(d)]), r), Y[r])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 4 == 0:
            s = score(va_rows)
            ap = average_precision_score(np.concatenate([y[r] for r in va_rows.values()]),
                                         np.concatenate([s[d] for d in va_rows]))
            if log is not None:
                log.append((ep + 1, float(ap)))
            if ap > best:
                best = ap
                state = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, q in zip(params, state):
            p.copy_(q)
    out = np.full(len(y), np.nan, dtype=np.float32)
    rows = {d: E.rows(d) for d in score_days}
    for d, s in score(rows).items():
        out[rows[d].numpy()] = s
    return out


def fit_gae(E, snaps, train_days, seed, epochs=25, sample=100_000):
    """Edge-level graph autoencoder (idea 24 + 25). From the past graph alone it must
    (a) reconstruct a transaction's own attributes and (b) tell the real payee from a
    random one. It never sees labels. Returns two errors and the account embeddings."""
    torch.manual_seed(seed)
    enc = SAGE(next(iter(snaps.values())).x.shape[1])
    attr, link = mlp(32, E.n_tx), mlp(32, 1)
    opt = torch.optim.Adam([*enc.parameters(), *attr.parameters(), *link.parameters()], 5e-3)
    n = next(iter(snaps.values())).x.shape[0]
    rows = {d: E.rows(d) for d in snaps}
    pair = lambda z, a, b: torch.cat([z[a], z[b]], 1)
    for ep in range(epochs):
        for d in np.random.default_rng(seed * 1000 + ep).permutation(train_days):
            r = rows[int(d)]
            r = r[torch.randint(len(r), (sample,))]
            z = enc(snaps[int(d)])
            h = pair(z, E.src[r], E.dst[r])
            fake = pair(z, E.src[r], E.dst[r][torch.randperm(len(r))])
            loss = (F.mse_loss(attr(h), E.Z[r, :E.n_tx])
                    + F.softplus(-link(h)).mean() + F.softplus(link(fake)).mean())
            opt.zero_grad(); loss.backward(); opt.step()
    N = len(E.src)
    errs, emb = np.zeros((N, 2), np.float32), np.zeros((N, 32), np.float32)
    with torch.no_grad():
        for d, r in rows.items():
            z = enc(snaps[d])
            for b in r.split(200_000):
                h, i = pair(z, E.src[b], E.dst[b]), b.numpy()
                errs[i, 0] = ((attr(h) - E.Z[b, :E.n_tx]) ** 2).mean(1).numpy()
                errs[i, 1] = F.softplus(-link(h)).squeeze(1).numpy()
                emb[i] = h.numpy()
    return errs, emb


def combine(errs, train):
    """Sum of the two errors after scaling each with training statistics."""
    return ((errs - errs[train].mean(0)) / (errs[train].std(0) + 1e-9)).sum(1)
