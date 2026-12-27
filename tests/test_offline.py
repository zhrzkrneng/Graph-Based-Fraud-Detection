import numpy as np

from fraudgraph.groups import group_features, group_risk_features
from fraudgraph.offline import N_BACK, N_WINDOW, later_risk_features, later_windows, shape_features
from fraudgraph.windows import STATS, WINDOWS, risk_features
from test_windows import toy

CUTS = (0, 360, 480, 600)


def every_feature(d, train):
    W = np.zeros((len(d), N_WINDOW), np.float32)
    later_windows(d, train, CUTS, W)
    s = (d["amt_paid"] / 40).to_numpy()
    assert risk_features(d, s).shape[1] == N_BACK
    return np.hstack([W, shape_features(d, train, CUTS), later_risk_features(d, train, s, CUTS)])


def test_a_part_never_sees_the_next_part():
    d, train = toy(), np.arange(600) < 360
    a = every_feature(d, train)
    for lo, hi in ((0, 360), (360, 480)):
        e = d.copy()
        e.loc[hi:, ["src", "dst", "amt_paid", "format"]] = [3, 4, 999.0, "ACH"]
        b = every_feature(e, train)
        np.testing.assert_array_equal(a[lo:hi], b[lo:hi])
        assert not np.array_equal(a[hi:], b[hi:], equal_nan=True)


def test_later_windows_match_brute_force():
    d, train = toy(), np.arange(600) < 360
    W = np.zeros((600, N_WINDOW), np.float32)
    later_windows(d, train, CUTS, W)
    t, k = d["minute"].to_numpy(), len(STATS)
    for i in (5, 200, 365, 450, 500):
        seen = np.arange(600) < next(c for c in CUTS[1:] if i < c)
        for j, (role, own) in enumerate((("src", "src"), ("src", "dst"), ("dst", "src"), ("dst", "dst"))):
            for w, width in enumerate(WINDOWS.values()):
                m = seen & (t > t[i]) & (t <= t[i] + width) & (d[own] == d[role][i]).to_numpy()
                assert W[i, (j * len(WINDOWS) + w) * k] == m.sum()


def test_two_sided_group_matches_brute_force():
    r = np.random.default_rng(1)
    d = toy(300).assign(src=r.integers(0, 90, 300), dst=r.integers(0, 90, 300))
    train, s = np.ones(300, bool), r.random(300).astype(np.float32)
    F, names = group_features(d, train, ahead=True)
    Z, risk_names = group_risk_features(d, train, s, ahead=True)
    t, u, v = (d[c].to_numpy() for c in ("minute", "src", "dst"))
    for i in range(0, 300, 7):
        m = (np.abs(t - t[i]) <= 2880) & (np.arange(300) != i)
        near = np.r_[u[i], v[i]]
        one = m & (np.isin(u, near) | np.isin(v, near))
        near = np.r_[near, u[one], v[one]]
        two = m & (np.isin(u, near) | np.isin(v, near))
        assert F[i, names.index("group_all_2d_edges")] == two.sum()
        np.testing.assert_allclose(Z[i, risk_names.index("group_all_2d_risk_total")],
                                   s[two].sum(), rtol=1e-4)


def test_rows_kept_on_disk_give_the_same_model(tmp_path):
    from scripts import benchmark as B
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 5)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=6000) > 2).astype(int)
    scores = []
    for path in (None, tmp_path / "rows.npy"):
        m, trees = B.fit([X[:, :2], X[:, 2:]], y, 3600, 4800, 0, 2, path)
        scores.append(B.predict(m, [X], np.arange(4800, 6000), trees))
    assert np.array_equal(*scores)
