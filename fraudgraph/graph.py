"""Daily graph snapshots: day d is scored with the graph of days < d."""
import numpy as np
import scipy.sparse as sp
import torch

from .features import pagerank


def _norm(A):
    deg = np.asarray(A.sum(1)).ravel()
    return (sp.diags(np.divide(1.0, deg, out=np.zeros(len(deg)), where=deg > 0)) @ A).tocsr()


def _torch(A):
    A = A.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                   torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(A.data), size=A.shape)


class SparseMean(torch.autograd.Function):
    """Multiply by a fixed sparse matrix, with the transpose supplied for the backward."""
    @staticmethod
    def forward(ctx, M, Mt, x):
        ctx.Mt = Mt
        return M @ x

    @staticmethod
    def backward(ctx, g):
        return None, None, ctx.Mt @ g


class Snapshot:
    def __init__(self, src, dst, amt, n, days):
        ones = np.ones(len(src))
        C = sp.csr_matrix((ones, (src, dst)), shape=(n, n))       # transaction counts
        A = C.copy()
        A.data[:] = 1.0                                           # who paid whom
        out_mean, in_mean = _norm(A), _norm(A.T.tocsr())
        self.ops = [(_torch(M), _torch(M.T)) for M in (out_mean, in_mean)]
        c_out, c_in = np.bincount(src, minlength=n), np.bincount(dst, minlength=n)
        a_out, a_in = np.bincount(src, amt, n), np.bincount(dst, amt, n)
        deg_out, deg_in = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel()
        self.x = np.stack([
            np.log1p(c_out / days), np.log1p(c_in / days),
            np.log1p(deg_out / days), np.log1p(deg_in / days),
            a_out / np.maximum(c_out, 1), a_in / np.maximum(c_in, 1),
            (c_out + c_in == 0).astype(float), np.log(pagerank(src, dst, n)),
        ], 1).astype(np.float32)


def snapshots(df, amt, days, train_days):
    src, dst, day = (df[c].to_numpy() for c in ("src", "dst", "day"))
    n = int(max(src.max(), dst.max())) + 1
    out = {}
    for d in days:
        past = day < d
        out[d] = Snapshot(src[past], dst[past], amt[past], n, d - 1)
    ref = np.concatenate([out[d].x for d in days if d in train_days])
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    for s in out.values():
        s.x = torch.from_numpy(np.clip((s.x - mu) / sd, -5, 5).astype(np.float32))
    return out
