"""Load the IBM AML (HI-Small or LI-Small) transactions and their laundering-pattern labels."""
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["ts", "from_bank", "from_acc", "to_bank", "to_acc", "amt_recv", "cur_recv",
        "amt_paid", "cur_paid", "format", "y"]
KEY = COLS[:-1]
# Transactions after 10 Sept are a simulator artefact: ~1,100 rows, >55% laundering.
LAST_DAY = 10
WARMUP_DAYS = (1,)            # history only, never scored
TRAIN_DAYS = (2, 3, 4, 5, 6)
VAL_DAYS = (7, 8)
TEST_DAYS = (9, 10)


def _read(source):
    return pd.read_csv(source, header=None, names=COLS, dtype={
        "from_bank": "int64", "to_bank": "int64", "from_acc": str, "to_acc": str})


def read_patterns(path):
    """Parse the patterns file into one row per transaction with a `pattern` name."""
    rows, name = [], None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("BEGIN"):
            name = line.split(" - ", 1)[1].split(":")[0].strip()
        elif line.startswith("END") or not line:
            name = None if line else name
        else:
            rows.append(line.split(",") + [name])
    df = pd.DataFrame(rows, columns=COLS + ["pattern"])
    return df.astype({"from_bank": "int64", "to_bank": "int64", "amt_recv": float,
                      "amt_paid": float, "y": int})


def load(data_dir, last_day=LAST_DAY, name="HI-Small"):
    data_dir = Path(data_dir)
    with open(data_dir / f"{name}_Trans.csv") as f:
        next(f)
        df = _read(f)
    pat = read_patterns(data_dir / f"{name}_Patterns.txt").drop(columns="y")
    df = df.drop_duplicates().merge(pat.drop_duplicates(KEY), on=KEY, how="left")
    df["pattern"] = df["pattern"].fillna("NONE")
    ts = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df["minute"] = ((ts - pd.Timestamp("2022-09-01")).dt.total_seconds() // 60).astype("int64")
    df["day"] = df["minute"] // 1440 + 1
    df = df[df["day"] <= last_day].sort_values("minute", kind="stable").reset_index(drop=True)

    n = len(df)
    src = df["from_bank"].astype(str) + "_" + df["from_acc"]
    dst = df["to_bank"].astype(str) + "_" + df["to_acc"]
    ids = pd.factorize(pd.concat([src, dst], ignore_index=True))[0]
    df["src"], df["dst"] = ids[:n], ids[n:]
    return df.drop(columns=["ts", "from_acc", "to_acc"])


def split_masks(day):
    day = np.asarray(day)
    return {k: np.isin(day, d) for k, d in
            {"train": TRAIN_DAYS, "val": VAL_DAYS, "test": TEST_DAYS}.items()}
