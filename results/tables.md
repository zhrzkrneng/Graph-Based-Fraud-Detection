## pr_auc by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.003 ± 0.000 |
| Graph autoencoder (no labels)  | 0.014 ± 0.003 |
| XGBoost: transaction only      | 0.074 ± 0.001 |
| + account history              | 0.278 ± 0.007 |
| + graph features               | 0.451 ± 0.010 |
| GraphSAGE                      | 0.284 ± 0.070 |
| XGBoost graph + anomaly errors | 0.459 ± 0.012 |
| Fusion: errors + embeddings    | 0.449 ± 0.015 |

## recall@1000 by share of labels

| model                          | 100%          |
|:-------------------------------|:--------------|
| Autoencoder (no labels)        | 0.008 ± 0.004 |
| Graph autoencoder (no labels)  | 0.062 ± 0.010 |
| XGBoost: transaction only      | 0.150 ± 0.003 |
| + account history              | 0.353 ± 0.002 |
| + graph features               | 0.474 ± 0.003 |
| GraphSAGE                      | 0.347 ± 0.051 |
| XGBoost graph + anomaly errors | 0.481 ± 0.006 |
| Fusion: errors + embeddings    | 0.467 ± 0.011 |
