import numpy as np
import pandas as pd

from fraudgraph.groups import RISK, SHAPE, group_features, group_risk_features
from test_windows import toy


def every_feature(d, train):
    s = (d["amt_paid"] / 40).to_numpy()
    return np.hstack([group_features(d, train)[0], group_risk_features(d, train, s)[0]])


def test_future_does_not_change_group_features():
    d, train = toy(), np.arange(600) < 300
    late = (d["minute"] > 4 * 1440).to_numpy()
    e = d.copy()
    e.loc[late, ["src", "dst", "amt_paid", "format"]] = [3, 4, 999.0, "ACH"]
    a, b = every_feature(d, train), every_feature(e, train)
    np.testing.assert_array_equal(a[~late], b[~late])
    assert not np.array_equal(a[late], b[late])


def test_group_matches_brute_force():
    r = np.random.default_rng(1)          # sparse, so that the limits per account never bind
    d = toy(300).assign(src=r.integers(0, 90, 300), dst=r.integers(0, 90, 300))
    s = r.random(300).astype(np.float32)
    train = np.ones(300, bool)
    X = dict(zip(*[iter(x) for x in (group_features(d, train)[1], group_features(d, train)[0].T)]))
    F, names = group_risk_features(d, train, s)
    Z = dict(zip(names, F.T))
    t, ach = d["minute"].to_numpy(), (d["format"] == "ACH").to_numpy()
    u, v = d["src"].to_numpy(), d["dst"].to_numpy()
    for i in range(20, 300, 7):
        for g, w, ok in (("ach_4d", 5760, ach), ("all_2d", 2880, np.ones(300, bool))):
            m = ok & (t < t[i]) & (t >= t[i] - w)
            one = m & (np.isin(u, [u[i], v[i]]) | np.isin(v, [u[i], v[i]]))
            near = np.r_[u[one], v[one], u[i], v[i]]
            two = m & (np.isin(u, near) | np.isin(v, near))
            assert X[f"group_{g}_edges"][i] == two.sum()
            assert X[f"group_{g}_accounts"][i] == len(np.unique(np.r_[u[two], v[two]]))
            assert X[f"group_{g}_through"][i] == len(np.intersect1d(u[two], v[two]))
            np.testing.assert_allclose(Z[f"group_{g}_risk_total"][i], s[two].sum(), rtol=1e-4)
            assert Z[f"group_{g}_risk_top"][i] == (s[two].max() if two.any() else 0)


def test_trail_and_components():
    d = pd.DataFrame({"src": [0, 1, 2, 5, 3], "dst": [1, 2, 3, 6, 0], "minute": [0, 10, 20, 20, 30],
                      "amt_paid": 10.0, "cur_paid": "A", "format": "ACH", "from_bank": 1})
    F, names = group_risk_features(d, np.ones(5, bool), [1.0, 0.5, 0.5, 0.0, 0.5])
    Z = dict(zip(names, F.T))
    assert Z["trail_length"].tolist() == [0, 1, 2, 0, 3]
    np.testing.assert_allclose(Z["trail_risk"][:3], [0, 1.0, 0.5 + 0.7 * 1.0])
    assert Z["component_0.4_src_edges"].tolist() == [0, 1, 2, 0, 3]
    assert Z["component_0.4_joined"].tolist() == [0, 0, 0, 0, 1]      # closes the ring
