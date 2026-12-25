import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_k(y, s, k=1000):
    top = np.argsort(-np.asarray(s), kind="stable")[:k]
    return float(np.asarray(y)[top].sum() / max(np.sum(y), 1))


def evaluate(y, s):
    y, s = np.asarray(y), np.asarray(s)
    return {"pr_auc": float(average_precision_score(y, s)),
            "recall@1000": recall_at_k(y, s),
            "roc_auc": float(roc_auc_score(y, s))}
