"""Turn the raw runs in results/*.jsonl into results/tables.md and results/figures/*.png.
Cells are mean ± standard deviation over seeds."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"ae": "Autoencoder (no labels)", "gae": "Graph autoencoder (no labels)",
         "xgb_tx": "XGBoost: transaction only", "xgb_history": "+ account history",
         "xgb_graph": "+ graph features", "sage": "GraphSAGE",
         "xgb_errors": "XGBoost graph + anomaly errors", "fusion": "Fusion: errors + embeddings",
         "xgb_vendor": "XGBoost history + vendor columns",
         "xgb_vendor_graph": "XGBoost graph + vendor columns"}
SETS = {"tx": "Transaction only", "history": "+ account history", "graph": "+ graph features"}
BENCH = {"first": "Graph features of the main experiments",
         "windows": "+ time windows, ACH activity, flow patterns",
         "risk": "+ risk of earlier transactions (two-stage)",
         "windows_no_currency": "Time windows etc., without currency habits",
         "risk_no_currency": "Two-stage, without currency habits"}
OFFLINE = {"offline windows": "Offline: later windows, patterns and groups",
           "offline risk": "+ risk of earlier and later transactions",
           "offline two": "+ second round of risk"}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
RES = Path("results")


def table(df, metric, column, names=NAMES):
    g = df.groupby(["model", column], sort=False)[metric].agg(["mean", "std", "size"])
    cell = g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}" if r["size"] > 1
                   else f"{r['mean']:.3f} (1 seed)", axis=1)
    t = cell.unstack(column)
    return t.reindex([m for m in names if m in t.index]).rename(index=names).fillna("")


def read(name):
    p = RES / name
    return pd.read_json(p, lines=True) if p.exists() else pd.DataFrame()


def bars(ax, stats, labels, title, xmax):
    ax.barh(range(len(stats)), stats["mean"], height=0.5, color=BLUE, zorder=2)
    ax.errorbar(stats["mean"], range(len(stats)), xerr=stats["std"], fmt="none",
                ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for i, (m, s) in enumerate(zip(stats["mean"], stats["std"])):
        ax.text(m + s + 0.02 * xmax, i, f"{m:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(stats)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    style(ax)


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.tick_params(length=0, colors=MUTED, labelsize=9)


def save(fig, name):
    (RES / "figures").mkdir(exist_ok=True)
    fig.savefig(RES / "figures" / name, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def figures(ibm, ieee, split):
    main = ibm[ibm["exp"] == "main"].groupby("model")["pr_auc"].agg(["mean", "std"])
    order = [m for m in NAMES if m in main.index]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars(ax, main.loc[order], [NAMES[m] for m in order],
         "IBM AML (synthetic), time split, all labels", 0.55)
    ax.set_xlabel("PR-AUC on test days (mean ± sd, 5 seeds)", color=MUTED, fontsize=9)
    save(fig, "ibm_models.png")

    if len(ieee) and len(split):
        time = ieee[(ieee["setting"] == "100%")].assign(model=lambda d: d["model"].str[4:])
        whole = split[split["subset"] == "all"]
        panels = [("Random split", whole[whole["split"] == "random"]),
                  ("Random, no shared accounts", whole[whole["split"] == "account-disjoint"]),
                  ("Time split (train on the past)", time)]
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.3), sharey=True)
        for ax, (title, d) in zip(axes, panels):
            bars(ax, d.groupby("model")["pr_auc"].agg(["mean", "std"]).loc[list(SETS)],
                 list(SETS.values()), title, 0.7)
        axes[0].set_ylim(2.5, -0.5)
        axes[1].set_xlabel("PR-AUC on IEEE-CIS (real payments; mean ± sd, 5 seeds)",
                           color=MUTED, fontsize=9)
        save(fig, "ieee_splits.png")

    d = ibm[(ibm["model"] == "xgb_graph") & ibm["exp"].isin(["seen", "unseen"])]
    d = d.pivot_table(index="setting", columns="exp", values="pr_auc").sort_values("seen")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hlines(range(len(d)), d.min(axis=1), d.max(axis=1), color="#c2c2c2", linewidth=2, zorder=1)
    for col, color, label in (("seen", BLUE, "Pattern present in training"),
                              ("unseen", ORANGE, "Pattern removed from training")):
        ax.scatter(d[col], range(len(d)), s=70, color=color, edgecolor="white", linewidth=1.5,
                   label=label, zorder=3)
    ax.set_yticks(range(len(d)), [p.capitalize() for p in d.index])
    ax.set_xlim(0, 0.55)
    style(ax)
    ax.set_title("XGBoost with graph features, scored on one laundering pattern at a time",
                 loc="left", fontsize=10, color=INK, pad=28)
    ax.set_xlabel("PR-AUC (mean of 3 seeds)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="lower left", bbox_to_anchor=(0, 1),
              labelcolor=MUTED, borderaxespad=0.2)
    save(fig, "ibm_unseen.png")


def main():
    ibm, ieee = read("runs.jsonl"), read("runs_ieee.jsonl")
    split, sage = read("runs_split_check.jsonl"), read("runs_sage_check.jsonl")
    out = []

    def add(title, t):
        out.extend([f"## {title}", "", t.to_markdown(), ""])

    for metric in ("pr_auc", "recall@1000"):
        add(f"IBM AML: {metric} by share of labels",
            table(ibm[ibm["exp"].isin(["main", "labels"])], metric, "setting"))
        d = ibm[ibm["exp"].isin(["seen", "unseen"])]
        d = d.groupby(["exp", "model", "seed"], as_index=False)[metric].mean()
        add(f"IBM AML: {metric} per laundering pattern, averaged over the 8 patterns",
            table(d, metric, "exp"))
    if len(sage):
        add("IBM AML: pr_auc of each day (diagnosis)", table(sage, "pr_auc", "part"))
    if len(ieee) and len(split):
        for metric in ("pr_auc", "recall@1000"):
            add(f"IEEE-CIS: {metric} by share of labels, and under a random split",
                table(ieee, metric, "setting"))
        split = split.assign(part=split["split"] + ": " + split["subset"])
        for metric in ("pr_auc", "roc_auc", "fraud_rate"):
            add(f"IEEE-CIS: {metric} and account overlap", table(split, metric, "part", SETS))
    bench = read("benchmark.jsonl")
    if len(bench):
        b = bench[bench["seed"] >= 0]
        for metric in ("f1", "precision", "recall", "pr_auc"):
            add(f"IBM AML, 60/20/20 split of the AML paper: {metric}",
                table(b, metric, "part", BENCH))
        one = bench[bench["seed"] < 0].pivot(index="model", columns="part", values="f1").round(3)
        add("IBM AML, 60/20/20 split of the AML paper: f1 of averaged models", one)
    li = read("benchmark_li.jsonl")
    if len(li):
        for metric in ("f1", "precision", "recall", "pr_auc"):
            add(f"IBM AML LI-Small, same protocol and settings: {metric}",
                table(li[li["seed"] >= 0], metric, "part", BENCH))
    ext = read("extensions.jsonl")
    if len(ext):
        names = {m: m for m in ext["model"].unique()}
        parts = [table(ext, m, "part", names).rename(columns={"validation": m})
                 for m in ("f1", "precision", "recall", "pr_auc")]
        add("Group features and graph network, HI-Small validation days only",
            pd.concat(parts, axis=1))
    sel, off = read("offline_selection.jsonl"), read("offline.jsonl")
    if len(sel) and len(off):
        runs = [("Offline version, HI-Small validation days only (selection)", sel)]
        runs += [(f"Offline version, {name}", d) for name, d in off.groupby("data")]
        for title, d in runs:
            for metric in ("f1", "precision", "recall", "pr_auc"):
                add(f"{title}: {metric}", table(d, metric, "part", OFFLINE))
    if (RES / "shortcut.json").exists():
        rows = []
        for name, r in json.loads((RES / "shortcut.json").read_text()).items():
            for rule, parts in r["rules"].items():
                for part, s in parts.items():
                    ci = [f"{lo:.3f} to {hi:.3f}" for lo, hi in
                          (s[k] for k in ("precision_95", "f1_95") if k in s)] or ["", ""]
                    rows.append([name, rule, part, s["flagged"], s["hits"], s["laundering"],
                                 *(f"{s[k]:.3f}" for k in ("precision", "recall", "f1")), *ci])
        add("Currency rule and its controls on four versions of IBM AML", pd.DataFrame(rows, columns=[
            "data", "rule", "part", "flagged", "hits", "laundering", "precision", "recall", "f1",
            "precision, 95% interval", "f1, 95% interval"]).set_index("data"))
    rel = read("exstraqt_reliance.jsonl")
    if len(rel):
        m = ["n_columns", "f1", "precision", "recall", "recall_rule", "recall_rest"]
        g = rel.groupby("columns", sort=False)
        t = g[m].mean().map("{:.3f}".format) + " ± " + g[m].std().map("{:.3f}".format)
        t["n_columns"], t["seeds"] = g["n_columns"].first(), g.size()
        add("ExSTraQt with and without currency, HI-Small test", t.rename(columns={
            "recall_rule": "recall, caught by the rule", "recall_rest": "recall, the rest"}))
    (RES / "tables.md").write_text("\n".join(out))
    figures(ibm, ieee, split)
    print("\n".join(out))


if __name__ == "__main__":
    main()
