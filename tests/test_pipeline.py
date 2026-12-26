import numpy as np
import pandas as pd
import pytest
import torch

from fraudgraph.data import read_patterns
from fraudgraph.features import build, pagerank, past_sum
from fraudgraph.graph import Snapshot, SparseMean
from fraudgraph.metrics import recall_at_k


def toy(n=600, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "minute": np.sort(r.integers(0, 10 * 1440, n)), "from_bank": r.integers(0, 3, n),
        "to_bank": r.integers(0, 3, n), "amt_recv": r.exponential(100, n),
        "amt_paid": r.exponential(100, n), "cur_recv": r.choice(["Euro", "US Dollar"], n),
        "cur_paid": r.choice(["Euro", "US Dollar"], n), "format": r.choice(["ACH", "Cash"], n),
        "src": r.integers(0, 25, n), "dst": r.integers(0, 25, n),
    }).assign(day=lambda d: d["minute"] // 1440 + 1)


def test_past_sum_matches_brute_force_with_ties():
    r = np.random.default_rng(1)
    k, t, v = r.integers(0, 5, 300), r.integers(0, 40, 300), r.random(300)
    got, gap = past_sum(k, t, v)
    for i in range(300):
        m = (k == k[i]) & (t < t[i])
        assert got[i] == pytest.approx(v[m].sum(), abs=1e-9)
        assert (np.isnan(gap[i]) if not m.any() else gap[i] == t[i] - t[m].max())


def test_features_match_brute_force():
    df = toy()
    F, _ = build(df)
    s, d, t = df["src"].values, df["dst"].values, df["minute"].values
    for i in (50, 300, 599):
        past, el = t < t[i], max(t[i], 1) / 1440
        assert F["dst_out_rate"][i] == pytest.approx(np.log1p((past & (s == d[i])).sum() / el), rel=1e-5)
        assert F["src_in_degree"][i] == pytest.approx(
            np.log1p(len(set(s[past & (d == s[i])])) / el), rel=1e-5)
        assert F["reverse_pair_rate"][i] == pytest.approx(
            np.log1p((past & (s == d[i]) & (d == s[i])).sum() / el), rel=1e-5)


def test_future_does_not_change_past_features():
    df = toy()
    cut = 7
    changed = df.copy()
    late = changed["day"] >= cut
    changed.loc[late, "src"] = 0
    changed.loc[late, "amt_paid"] = 1e6
    a, b = build(df)[0], build(changed)[0]
    early = (df["day"] < cut).to_numpy()
    pd.testing.assert_frame_equal(a[early], b[early])


def test_pagerank_is_a_distribution_and_ranks_the_sink_first():
    p = pagerank(np.array([0, 1, 2]), np.array([3, 3, 3]), 4)
    assert p.sum() == pytest.approx(4)
    assert p.argmax() == 3


def test_neighbour_mean_and_gradient():
    src, dst = np.array([0, 0, 0, 1]), np.array([1, 1, 2, 2])     # 0->1 repeated
    snap = Snapshot(src, dst, np.ones(4), 3, 1)
    x = torch.tensor([[1.0], [2.0], [4.0]], requires_grad=True)
    out = SparseMean.apply(*snap.ops[0], x)
    inc = SparseMean.apply(*snap.ops[1], x)
    assert out.flatten().tolist() == [3.0, 4.0, 0.0]
    assert inc.flatten().tolist() == [0.0, 1.0, 1.5]
    out.sum().backward()
    assert x.grad.flatten().tolist() == [0.0, 0.5, 1.5]


def test_patterns_parser(tmp_path):
    row = "2022/09/01 00:06,021174,A,012,B,1.5,Euro,1.5,Euro,ACH,1"
    f = tmp_path / "p.txt"
    f.write_text(f"BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16\n{row}\nEND LAUNDERING ATTEMPT - FAN-OUT\n\n"
                 f"BEGIN LAUNDERING ATTEMPT - STACK\n{row}\nEND LAUNDERING ATTEMPT - STACK\n")
    assert read_patterns(f)["pattern"].tolist() == ["FAN-OUT", "STACK"]


def test_recall_at_k():
    assert recall_at_k([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.2], k=2) == 0.5
