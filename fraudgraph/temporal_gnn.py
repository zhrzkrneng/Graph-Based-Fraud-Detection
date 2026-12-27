"""Past-only graph attention network over transactions.

Each transaction is a node. It receives messages from the most recent earlier transactions of
its two accounts, so information can only flow forward in time: two layers read the history of
the accounts and the history of their partners as it stood at each of those moments.
"""
import numba as nb
import numpy as np
import torch
from torch import nn

from .windows import _views, last_before

VIEWS = 4                       # payer as payer, payer as payee, payee as payer, payee as payee


@nb.njit(parallel=True)
def _latest(ptr, order, node, t, use, k):
    R = np.full((len(node), k), -1, np.int32)
    for i in nb.prange(len(node)):
        p, n, seen = last_before(ptr, order, t, node[i], t[i]), 0, 0
        while p >= ptr[node[i]] and n < k and seen < 200:
            if use[order[p]] == use[i]:
                R[i, n] = order[p]
                n += 1
            seen += 1
            p -= 1
    return R


def neighbours(df, k=8):
    """Latest k earlier transactions of the same class (ACH or not) per view; -1 is empty."""
    src, dst, t, out, inn = _views(df)
    ach = (df["format"] == "ACH").to_numpy()
    return np.hstack([_latest(*g, node, t, ach, k) for node in (src, dst) for g in (out, inn)])


class Layer(nn.Module):
    def __init__(self, dim, k, heads=4):
        super().__init__()
        self.role, self.heads = nn.Embedding(VIEWS, dim), heads
        self.time, self.key = nn.Linear(4, dim), nn.Linear(2 * dim, heads)
        self.value, self.out = nn.Linear(2 * dim, dim), nn.Linear(dim * (heads + 1), dim)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("view", torch.arange(VIEWS).repeat_interleave(k))

    def forward(self, h, near, link, empty):
        """h: (n, dim); near: (n, m, dim); link: (n, m, 4) relation of each pair."""
        m = near + self.role(self.view) + self.time(link)
        both = torch.cat([m, h[:, None].expand_as(m)], -1)
        w = self.key(torch.relu(both)).masked_fill(empty[..., None], -1e4)
        w = torch.softmax(w, 1) * (~empty[..., None])
        msg = torch.einsum("nmh,nmd->nhd", w, torch.relu(self.value(both))).flatten(1)
        return self.norm(h + torch.relu(self.out(torch.cat([h, msg], -1))))


class TemporalGNN(nn.Module):
    def __init__(self, n_in, dim=48, k=8, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.l1, self.l2 = Layer(dim, k), Layer(dim, k)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))


class Graph:
    """Scaled inputs, neighbour table and the pairwise relation of linked transactions."""
    def __init__(self, X, near, minute, amount):
        self.X, self.near = torch.as_tensor(X), near
        self.t, self.la = minute.astype(np.float32), amount.astype(np.float32)

    def link(self, i, j):
        dt = np.maximum(self.t[i][:, None] - self.t[j], 0)
        da = self.la[i][:, None] - self.la[j]
        return torch.as_tensor(np.stack([np.log1p(dt) / 8, np.exp(-dt / 1440), np.tanh(da),
                                         np.abs(da) < 0.02], -1).astype(np.float32))


def _step(layer, h, table, g, idx, at):
    """Update the transactions idx; at maps a neighbour id to its row in table."""
    j = g.near[idx]
    empty = torch.as_tensor(j < 0)
    j = np.maximum(j, 0)
    return layer(h, table[torch.as_tensor(at(j))], g.link(idx, j), empty)


def forward(model, g, idx):
    """Logits of a batch, computed on its two-step history only."""
    one = np.unique(np.r_[idx, np.maximum(g.near[idx], 0).ravel()])
    two = np.unique(np.r_[one, np.maximum(g.near[one], 0).ravel()])
    h0 = model.drop(model.enc(g.X[two]))
    h1 = _step(model.l1, h0[np.searchsorted(two, one)], h0, g, one, lambda j: np.searchsorted(two, j))
    me = np.searchsorted(one, idx)
    h2 = _step(model.l2, h1[me], h1, g, idx, lambda j: np.searchsorted(one, j))
    return model.head(torch.cat([h2, h0[np.searchsorted(two, idx)]], -1)).squeeze(-1)


@torch.no_grad()
def score_all(model, g, start=0, stop=None, chunk=50_000):
    """Probabilities of rows start..stop, layer by layer over all rows before stop."""
    model.eval()
    stop = len(g.X) if stop is None else stop
    parts = [np.arange(i, min(i + chunk, stop)) for i in range(0, stop, chunk)]
    h0 = torch.cat([model.enc(g.X[p]) for p in parts])
    h1 = torch.cat([_step(model.l1, h0[p], h0, g, p, lambda j: j) for p in parts])
    out = [torch.sigmoid(model.head(torch.cat([_step(model.l2, h1[p], h1, g, p, lambda j: j),
                                               h0[p]], -1)).squeeze(-1))
           for p in (q[q >= start] for q in parts) if len(p)]
    return torch.cat(out).numpy()


def train(g, y, rows, seed, evaluate, epochs=12, negatives=20, batch=1024, lr=2e-3, dim=48, k=8,
          say=lambda *_: None):
    """Fit on the given rows; every epoch uses all positives and a new sample of normal rows.
    `evaluate(model)` returns the validation score that selects the epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
    model = TemporalGNN(g.X.shape[1], dim, k)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * (len(pos) * (negatives + 1) // batch + 1)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    best, state = -1.0, None
    for epoch in range(epochs):
        model.train()
        mine = rng.permutation(np.r_[pos, rng.choice(neg, negatives * len(pos), replace=False)])
        for i in range(0, len(mine), batch):
            q = mine[i:i + batch]
            loss = nn.functional.binary_cross_entropy_with_logits(
                forward(model, g, q), torch.as_tensor(y[q], dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
        value = evaluate(model)
        say(epoch, round(float(loss), 4), round(value, 4))
        if value > best:
            best, state = value, {n: p.clone() for n, p in model.state_dict().items()}
    model.load_state_dict(state)
    return model, best
