import numpy as np
import pandas as pd
import polars as pl

from scripts.exstraqt_reliance import MISSING, SETS, Split


def test_batches_equal_a_direct_join(tmp_path):
    rng, acc = np.random.default_rng(0), [f"a{i}" for i in range(12)]
    nodes = pd.DataFrame(rng.random((12, 3)), columns=["usd", "size", "anomaly_score"]).assign(key=acc)
    nodes.loc[2, "size"] = np.nan
    pairs = [(s, t) for s in acc for t in acc if rng.random() < .5]
    edges = pd.DataFrame(pairs, columns=["source", "target"])
    edges["usd"] = rng.random(len(edges))
    trx = edges.sample(300, replace=True, random_state=0)[["source", "target"]].reset_index(drop=True)
    trx["amount"], trx["format"] = rng.random(300), rng.choice(["ACH", "Wire"], 300)
    trx["is_laundering"], trx["transaction_id"] = rng.random(300) < .1, np.arange(1, 301)
    for name, d in dict(nodes=nodes, edges=edges, trx=trx).items():
        pl.DataFrame(d.to_dict("list")).write_parquet(tmp_path / f"x_{name}.parquet")

    want = trx.merge(edges, on=["source", "target"], how="left")
    want = want.merge(nodes.rename(columns={c: f"{c}_source" for c in nodes if c != "key"}),
                      left_on="source", right_on="key", how="left").drop(columns="key")
    want = want.merge(nodes.rename(columns={"usd": "usd_target"}),
                      left_on="target", right_on="key", how="left")
    want["format"] = (want["format"] == "Wire").astype(float)
    pair = want[["anomaly_score", "anomaly_score_source"]]
    want["anomaly_scores_max"], want["anomaly_scores_mean"] = pair.max(axis=1), pair.mean(axis=1)

    split = Split(tmp_path, "x")
    columns = ["amount", "format", "usd", "usd_source", "usd_target", "size", "size_source",
               "anomaly_score", "anomaly_score_source", "anomaly_scores_max", "anomaly_scores_mean"]
    got = np.concatenate([split.batch(rows, columns, {"format": ["ACH", "Wire"]})
                          for rows in split.batches(size=70)])
    np.testing.assert_allclose(got, want[columns].fillna(MISSING).to_numpy(np.float32), rtol=1e-5)
    assert (got == np.float32(MISSING)).any()
    assert (split.ids == trx["transaction_id"]).all()


def test_no_currency_drops_every_currency_feature():
    keep = SETS["no currency"]
    gone = ["source_currency", "num_currencies_2_hop", "usd", "btc_target", "graph_1_hop_feat_eur_as_target",
            "inter_currency", "anomaly_score"]
    assert not any(map(keep, gone))
    assert all(map(keep, ["amount", "format", "ach", "bitcoin", "amount_sum_cycle", "graph_1_hop_feat_num_targets"]))
