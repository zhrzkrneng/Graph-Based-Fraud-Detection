import numpy as np
import pandas as pd
import pytest

from fraudgraph.windows import (PATTERN, STATS, WINDOWS, pattern_features, raw_features,
                                risk_features, window_features)


def toy(n=600, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "minute": np.sort(r.integers(0, 6 * 1440, n)), "src": r.integers(0, 12, n),
        "dst": r.integers(0, 12, n), "from_bank": r.integers(0, 3, n),
        "to_bank": r.integers(0, 3, n), "amt_paid": r.choice([10.0, 20.0, 35.5], n),
        "amt_recv": 10.0, "cur_paid": r.choice(["A", "B"], n), "cur_recv": "A",
        "format": r.choice(["ACH", "Cash"], n)})


def every_feature(d, train):
    score = (d["amt_paid"] / 40).to_numpy()
    return np.hstack([window_features(d, train)[0], pattern_features(d)[0], raw_features(d)[0],
                      risk_features(d, score)])


def test_future_does_not_change_past_features():
    d, train = toy(), np.arange(600) < 300
    late = (d["minute"] > 4 * 1440).to_numpy()
    e = d.copy()
    e.loc[late, ["src", "dst", "amt_paid", "format"]] = [3, 4, 999.0, "ACH"]
    a, b = every_feature(d, train), every_feature(e, train)
    np.testing.assert_array_equal(a[~late], b[~late])
    assert not np.array_equal(a[late], b[late], equal_nan=True)


def test_windows_match_brute_force():
    d = toy()
    F, names = window_features(d, np.ones(600, bool))
    t, X = d["minute"].to_numpy(), dict(zip(names, F.T))
    for i in (5, 150, 400, 599):
        for role in ("src", "dst"):
            for way, own, other in (("out", "src", "dst"), ("in", "dst", "src")):
                for name, w in WINDOWS.items():
                    m = (t < t[i]) & (t >= t[i] - w) & (d[own] == d[role][i]).to_numpy()
                    ach = m & (d["format"] == "ACH").to_numpy()
                    p = f"{role}_{way}_{name}_"
                    assert X[p + "n"][i] == m.sum()
                    assert X[p + "partners"][i] == d[other][m].nunique()
                    assert X[p + "ach_n"][i] == ach.sum()
                    assert X[p + "ach_partners"][i] == d[other][ach].nunique()
                    if m.any():
                        assert X[p + "gap"][i] == t[i] - t[m].max()


def test_scatter_gather_and_cycle_are_counted():
    # 0 pays 1, 2 and 3, which all pay 9; then 9 pays 0 back.
    rows = [(0, 1), (0, 2), (0, 3), (1, 9), (2, 9), (3, 9), (9, 0)]
    d = toy(len(rows)).assign(src=[a for a, _ in rows], dst=[b for _, b in rows],
                              minute=np.arange(len(rows)) * 10, format="ACH")
    F, names = pattern_features(d, windows=(1440,))
    X = dict(zip(PATTERN, F.T))
    assert X["payers_of_payee"][5] == 2            # 1 and 2 already paid 9
    assert X["shared_origin_max"][5] == 2          # both were paid by 0, who also paid 3
    assert X["cycle"][6] > 0 and X["cycle"][:6].sum() == 0


def test_risk_uses_strictly_earlier_scores():
    d = pd.DataFrame({"src": [0, 0, 0, 0], "dst": [1, 2, 3, 4], "minute": [0, 5, 5, 9]})
    R = risk_features(d, [0.9, 0.2, 0.5, 1.0])
    assert R[:, 0] == pytest.approx([0, 0.9, 0.9, 0.9])     # top score of the payer
    assert R[:, 1] == pytest.approx([0, 0.9, 0.9, 1.6])     # total
