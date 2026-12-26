import numpy as np
import pandas as pd
import pytest

from fraudgraph.ieee import DAY, account_proxy, build


def toy(n=500, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"TransactionDT": np.sort(r.integers(DAY, 180 * DAY, n)),
                      "TransactionAmt": r.exponential(50, n), "ProductCD": r.choice(list("WC"), n),
                      "card1": r.integers(0, 6, n), "addr1": r.choice([1.0, 2.0, np.nan], n),
                      "card4": "visa", "card6": "debit",
                      "P_emaildomain": r.choice(["a", "b", None], n),
                      "R_emaildomain": r.choice(["a", None], n),
                      "DeviceInfo": r.choice(["x", "y", "z", None], n), "V1": r.random(n), "C1": 1.0})
    for c in ("card2", "card3", "card5", "addr2", "dist1"):
        d[c] = r.random(n)
    d["D1"] = np.floor(d["TransactionDT"] / DAY) - r.integers(0, 2, n)      # few start days
    for i in range(1, 10):
        d[f"M{i}"] = "T"
    return d


def test_graph_features_match_brute_force():
    d = toy()
    F, _ = build(d)
    acc, t = account_proxy(d), d["TransactionDT"].to_numpy()
    dev = d["DeviceInfo"].to_numpy(dtype=object)
    for i in (100, 350, 499):
        past = t < t[i]
        el = max(t[i] / DAY, 1)
        if dev[i] is None or pd.isna(dev[i]):
            assert np.isnan(F["DeviceInfo_accounts"][i])
        else:
            same = past & (dev == dev[i])
            assert F["DeviceInfo_accounts"][i] == pytest.approx(np.log1p(len(set(acc[same])) / el), rel=1e-5)
            assert F["DeviceInfo_seen"][i] == pytest.approx(np.log1p((same & (acc == acc[i])).sum()), rel=1e-5)
        mine = {x for x in dev[past & (acc == acc[i])] if not pd.isna(x)}
        assert F["DeviceInfo_acc_degree"][i] == pytest.approx(np.log1p(len(mine)), rel=1e-5)


def test_future_does_not_change_past_features():
    d = toy()
    late = d["TransactionDT"] > 150 * DAY
    e = d.copy()
    e.loc[late, ["card1", "DeviceInfo", "TransactionAmt"]] = [0, "x", 9999.0]
    a, b = build(d)[0], build(e)[0]
    pd.testing.assert_frame_equal(a[~late], b[~late])


def test_grouped_split_keeps_accounts_apart():
    from fraudgraph.ieee import grouped_split
    groups = np.random.default_rng(0).integers(0, 2000, 10_000)
    sizes = [6000, 2000, 2000]
    parts = grouped_split(groups, sizes, seed=1)
    assert sorted(np.concatenate(parts)) == list(range(10_000))
    sets = [set(groups[p]) for p in parts]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert all(abs(len(p) - s) < 100 for p, s in zip(parts, sizes))


def test_missing_address_or_age_does_not_merge_cards():
    d = pd.DataFrame({"card1": [1, 2, 1, 2, 1], "addr1": [np.nan, np.nan, np.nan, 5.0, 5.0],
                      "D1": [0.0, 0.0, 0.0, np.nan, np.nan], "TransactionDT": [DAY] * 5})
    a = account_proxy(d)
    assert (a >= 0).all()
    assert a[0] == a[2] and len({a[0], a[1], a[3], a[4]}) == 4
