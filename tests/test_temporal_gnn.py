import numpy as np
import torch

from fraudgraph.temporal_gnn import Graph, TemporalGNN, forward, neighbours, score_all
from test_windows import toy


def build(d, seed=0):
    X = np.column_stack([d["amt_paid"] / 40, d["format"] == "ACH", d["src"] / 12]).astype(np.float32)
    return Graph(X, neighbours(d), d["minute"].to_numpy(), np.log(d["amt_paid"].to_numpy()))


def test_messages_come_from_strictly_earlier_transactions():
    d = toy()
    t, near = d["minute"].to_numpy(), neighbours(d)
    i, j = np.nonzero(near >= 0)
    assert len(i) and (t[near[i, j]] < t[i]).all()


def test_future_does_not_change_scores_and_both_paths_agree():
    d = toy()
    torch.manual_seed(0)
    model = TemporalGNN(3).eval()
    late = (d["minute"] > 4 * 1440).to_numpy()
    e = d.copy()
    e.loc[late, ["src", "dst", "amt_paid", "format"]] = [3, 4, 999.0, "ACH"]
    a, b = score_all(model, build(d)), score_all(model, build(e))
    np.testing.assert_allclose(a[~late], b[~late], atol=1e-6)
    assert np.abs(a[late] - b[late]).max() > 1e-4
    idx = np.array([5, 300, 599])
    with torch.no_grad():
        np.testing.assert_allclose(torch.sigmoid(forward(model, build(d), idx)), a[idx], atol=1e-5)
    np.testing.assert_allclose(score_all(model, build(d), start=400), a[400:], atol=1e-6)
