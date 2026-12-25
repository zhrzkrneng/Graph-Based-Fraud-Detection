"""Small GraphSAGE sweep, judged on validation days only. Writes results/sage_tuning.json."""
import json

import torch

from fraudgraph.models import fit_sage
from scripts.run import Bench

if __name__ == "__main__":
    torch.set_num_threads(4)
    b = Bench("cache", "results/runs.jsonl", 4)
    res = []
    for lr, hidden in [(5e-3, 32), (1e-2, 32), (1e-2, 64), (2e-2, 32), (2e-2, 64)]:
        log = []
        fit_sage(b.E, b.snaps, b.y, b.masks["train"], b.masks["val"], [], seed=100,
                 epochs=240, lr=lr, hidden=hidden, log=log)
        res.append(dict(lr=lr, hidden=hidden, val_pr_auc=log))
        print(lr, hidden, "best", max(log, key=lambda x: x[1]), "ep40", log[9], "last", log[-1], flush=True)
    json.dump(res, open("results/sage_tuning.json", "w"))
